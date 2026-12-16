// The kernels of the composite op logSumExp (ops/definitions/composite/reduce.js) for float32,
// over any axes: log(sum(exp(x - shift))) + shift for each group, where the shift is the group's
// largest value if that is finite and 0 if not, as the decomposition takes it (so that a group with
// +Infinity gives +Infinity, one of -Infinity alone or none -Infinity, one with NaN NaN). One of an
// invocation per result, which walks its group twice (its largest value, then the exps), and one
// of a workgroup per result for long groups, whose invocations take every WORKGROUP-th element and
// add up the largest value and the exps in trees in workgroup memory, as softmax's shared kernel
// does (softmax.js). Lowered, logSumExp read x three times and wrote the shifted exps between;
// GPT-2's loss is a logSumExp of 4096 rows of 50,257 scores. They calculate in f32 in their own
// order, within the precision promised on a GPU of the decomposition.

import { gridFor, perElement, shaderFor, treeCombine, WORKGROUP } from "../wgsl/index.js";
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

/** logSumExp of long groups: a workgroup per result. */
export function logSumExpSharedShader(node, target) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { results, count, base, offset } = reductionGeometry(x.shape, node.attrs.axes, ["o", "r"]);
    const grid = gridFor(results, 1, shader.maxWorkgroups);
    // Each invocation's elements; a workgroup past the last result reads nothing.
    const each = (body) => [
        "    if (valid) {",
        `        for (var r = local.x; r < ${count}u; r += ${WORKGROUP}u) {`,
        `            let value = input0[base + ${offset}];`,
        ...body.map((line) => `            ${line}`),
        "        }",
        "    }"
    ];
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        `var<workgroup> partial: array<f32, ${WORKGROUP}>;`,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let o = group.x + group.y * ${grid.stride}u;`,
        `    let valid = o < ${results}u;`,
        `    let base = ${base};`,
        `    var sum = ${negativeInfinity("o")};`,
        ...each([`sum = ${shader.max("sum", "value", "f32")};`]),
        ...treeCombine((a, b) => shader.max(a, b, "f32")),
        "    let largest = partial[0];",
        `    let shift = select(0.0, largest, ${finite("largest")});`,
        "    workgroupBarrier();",
        "    sum = 0.0;",
        ...each([`sum += ${shader.math("expF32", "value - shift")};`]),
        ...treeCombine((a, b) => `${a} + ${b}`),
        "    if (valid && local.x == 0u) {",
        `        output0[o] = ${shader.math("logF32", "partial[0]")} + shift;`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": results };
}
