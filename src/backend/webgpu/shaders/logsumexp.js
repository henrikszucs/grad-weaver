// The kernels of the composite op logSumExp (ops/definitions/composite/reduce.js) for float32,
// over any axes: log(sum(exp(x - shift))) + shift for each group, where the shift is the group's
// largest value if that is finite and 0 if not, as the decomposition takes it (so that a group with
// +Infinity gives +Infinity, one of -Infinity alone or none -Infinity, one with NaN NaN). One of an
// invocation per result, which walks its group twice (its largest value, then the exps), and one
// of a workgroup per result for long groups, which reads its group once: each invocation takes
// every WORKGROUP-th element and keeps the largest finite value so far and the sum of the exps of
// the finite values less it, scaled down where a larger one comes (an online sum, as
// FlashAttention's softmax), and NaN or +Infinity where it met one; a tree in workgroup memory
// joins the invocations' parts. Lowered, logSumExp read x three times and wrote the shifted exps
// between; GPT-2's loss is a logSumExp of 4096 rows of 50,257 scores, which two walks took 2.1 ms
// on "cuda" to read. They calculate in f32 in their own order, within the precision promised on a
// GPU of the decomposition.

import { gridFor, perElement, shaderFor, WORKGROUP } from "../wgsl/index.js";
import { reductionGeometry } from "./reduce.js";

// From this group size on a workgroup per result pays (softmax's rule, softmax.js).
const LONG_GROUP = 256;

// True where a float32 value (WGSL) is finite, from its bits.
const finite = (value) => `(bitcast<u32>(${value}) & 0x7fffffffu) < 0x7f800000u`;

// -Infinity, made at run time from a u32 the shader has (`name`): WGSL refuses an infinite constant.
const negativeInfinity = (name) => `bitcast<f32>(0xff800000u | (${name} & 0u))`;

/** Whether logSumExpSharedShader() is the faster kernel for a node. */
export function logSumExpSharedPays(node) {
    return reductionGeometry(node.inputs[0].shape, node.attrs.axes).count >= LONG_GROUP;
}

/** logSumExp: an invocation per result. */
export function logSumExpRowsShader(node, target) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { results, count, base, offset } = reductionGeometry(x.shape, node.attrs.axes, ["o", "r"]);
    const main = perElement(results, shader.maxWorkgroups, "o");
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        ...main.lines,
        `    let base = ${base};`,
        `    var largest = ${negativeInfinity("o")};`,
        `    for (var r = 0u; r < ${count}u; r++) {`,
        `        largest = ${shader.max("largest", `input0[base + ${offset}]`, "f32")};`,
        "    }",
        `    let shift = select(0.0, largest, ${finite("largest")});`,
        "    var sum = 0.0;",
        `    for (var r = 0u; r < ${count}u; r++) {`,
        `        sum += ${shader.math("expF32", `input0[base + ${offset}] - shift`)};`,
        "    }",
        `    output0[o] = ${shader.math("logF32", "sum")} + shift;`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": results };
}

/**
 * logSumExp of long groups: a workgroup per result, which reads its group once. A part of a group
 * is a vec3: its largest finite value (-Infinity where it has none), the sum of the exps of its
 * finite values less that (0 where it has none), and the sum of its NaNs and +Infinities (0 where
 * it has none, NaN or +Infinity otherwise: the result where it is not 0).
 */
export function logSumExpSharedShader(node, target) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { results, count, base, offset } = reductionGeometry(x.shape, node.attrs.axes, ["o", "r"]);
    const grid = gridFor(results, 1, shader.maxWorkgroups);
    const exp = (value) => shader.math("expF32", value);
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        `var<workgroup> partial: array<vec3<f32>, ${WORKGROUP}>;`,
        "",
        // Two parts as one; a part without finite values adds nothing to the sum (its largest is
        // -Infinity, which less -Infinity is no number).
        "fn joined(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {",
        `    let largest = ${shader.max("a.x", "b.x", "f32")};`,
        `    let first = select(0.0, a.y * ${exp("a.x - largest")}, a.y > 0.0);`,
        `    let second = select(0.0, b.y * ${exp("b.x - largest")}, b.y > 0.0);`,
        "    return vec3<f32>(largest, first + second, a.z + b.z);",
        "}",
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let o = group.x + group.y * ${grid.stride}u;`,
        `    let valid = o < ${results}u;`,
        `    let base = ${base};`,
        `    var largest = ${negativeInfinity("o")};`,
        "    var sum = 0.0;",
        "    var special = 0.0;",
        // Each invocation's elements; a workgroup past the last result reads nothing.
        "    if (valid) {",
        `        for (var r = local.x; r < ${count}u; r += ${WORKGROUP}u) {`,
        `            let value = input0[base + ${offset}];`,
        `            if (${finite("value")}) {`,
        "                if (value > largest) {",
        `                    sum = sum * ${exp("largest - value")} + 1.0;`,
        "                    largest = value;",
        "                } else {",
        `                    sum += ${exp("value - largest")};`,
        "                }",
        "            } else if (bitcast<u32>(value) != 0xff800000u) {",
        "                special += value;",
        "            }",
        "        }",
        "    }",
        "    partial[local.x] = vec3<f32>(largest, sum, special);",
        "    workgroupBarrier();",
        `    for (var width = ${WORKGROUP / 2}u; width > 0u; width = width / 2u) {`,
        "        if (local.x < width) {",
        "            partial[local.x] = joined(partial[local.x], partial[local.x + width]);",
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (valid && local.x == 0u) {",
        "        let total = partial[0];",
        `        output0[o] = select(${shader.math("logF32", "total.y")} + total.x, total.z, bitcast<u32>(total.z) != 0u);`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": results };
}
