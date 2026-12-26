// The shader of reduceSum, reduceMean and reduceMax over any axes, with one invocation or one
// workgroup per result, many results of an invocation each in bands. Reductions with few, long results are split instead (reduce-split.js).

import { getDType } from "../../../core/dtype/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { reductionAxes } from "../../gpu/geometry.js";
import { offsetExpression, perElement, rowBands, shaderFor, treeCombine, WORKGROUP, ZERO } from "../wgsl/index.js";

// The smallest value of a dtype, as a WGSL expression of its compute type: where reduceMax
// starts for an axis of size 0, as on the host (and indexMax for a slice no index names). WGSL
// refuses an infinite constant, so -Infinity is made from bits and a value the shader computes
// (`variable` & 0u is 0: a u32 of the shader's); f64's for the "vulkan" backend, whose compiler
// takes the constant.
export function smallestOf(dtype, type, variable = "o") {
    const { kind, bits, signed } = getDType(dtype);
    if (kind === "float") {
        return type === "f64" ? "bitcast<f64>(0xfff0000000000000)" : `bitcast<f32>(0xff800000u | (${variable} & 0u))`;
    }
    if (kind === "int" && signed) {
        return bits === 32 ? "bitcast<i32>(0x80000000u)" : `${-(2 ** (bits - 1))}i`;
    }
    return ZERO[type];
}

// How many results a reduction of `shape` over `axes` has, how many elements each adds up, and
// where they are: `base` is the offset of a result's first element (the result numbered by the
// WGSL variable `result`), `offset` that of its element `element` from there. The kept axes
// number the results, the reduced axes the elements.
export function reductionGeometry(shape, axes, [result, element] = ["o", "r"]) {
    const { keptShape, keptStrides, reducedShape, reducedStrides } = reductionAxes(shape, axes);
    return {
        "results": sizeOf(keptShape),
        "count": sizeOf(reducedShape),
        "base": offsetExpression(result, keptShape, keptStrides),
        "offset": offsetExpression(element, reducedShape, reducedStrides)
    };
}

// What a reduction of `count` elements stores for its sum (of compute type `type`): reduceMean
// divides it. A mean of nothing is 0 / 0, which is NaN, as on the host. WGSL refuses a NaN
// constant, so its bits are made from a value the shader computes (o & 0u is 0); f64's as
// smallestOf()'s.
export function finishOf(op, count, type = "f32") {
    if (op !== "reduceMean") {
        return (sum) => sum;
    }
    if (count === 0) {
        return () => (type === "f64" ? "bitcast<f64>(0x7ff8000000000000)" : "bitcast<f32>(0x7fc00000u | (o & 0u))");
    }
    return (sum) => `${sum} / ${count}.0`;
}

/**
 * reduceSum, reduceMean and reduceMax over any axes: reduceShader(), where many results are sums
 * over the last axes (an invocation each along a row of neighbours) in bands (rowBands()).
 * Returns { passes, scratch }.
 */
export function reducePasses(node, target) {
    const [x] = node.inputs;
    const { keptShape, keptStrides, reducedShape } = reductionAxes(x.shape, node.attrs.axes);
    const count = sizeOf(reducedShape);
    // Over the last axes: a result's elements are neighbours, a step along a kept axis passes them all.
    const rows = count <= WORKGROUP && keptStrides.every((stride) => stride >= count);
    return { "passes": rowBands(sizeOf(keptShape), rows ? count : 0).map(([from, results]) => reduceShader(node, target, from, results)), "scratch": 0 };
}

/**
 * The pass of reducePasses() for `results` results from `from` on. Short sums take one
 * invocation per result; long ones take a workgroup per result, whose invocations add every
 * 256th element and then combine their partial sums in workgroup memory.
 */
function reduceShader(node, target, from, results) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const { count, base, offset } = reductionGeometry(x.shape, node.attrs.axes);
    const type = shader.computeOf(dtype);
    // reduceMax keeps the largest value so far, starting from the first element of the row
    // (taking it twice changes nothing), so that it needs no smallest value to start from.
    const max = node.op === "reduceMax";
    const combine = max ? (a, b) => shader.max(a, b, type) : (a, b) => `${a} + ${b}`;
    const finish = finishOf(node.op, count, type);
    const result = (sum) => shader.store(shader.round(finish(sum), dtype), dtype);
    const element = () => shader.widen("x", x.dtype, type);
    const first = () => [`let firstValue = ${shader.load("input0[base]", x.dtype)};`, `sum = ${shader.widen("firstValue", x.dtype, type)};`];
    const lines = shader.buffers([x.dtype], [dtype]);
    if (count <= WORKGROUP) {
        const main = perElement(results, shader.maxWorkgroups, "o", [], from);
        let start = [`var sum = ${ZERO[type]};`];
        if (max) {
            start = count === 0 ? [`var sum = ${smallestOf(dtype, type)};`] : [`var sum = ${ZERO[type]};`, ...first()];
        }
        lines.push(
            "",
            ...main.lines,
            `    let base = ${base};`,
            ...start.map((line) => `    ${line}`),
            `    for (var r = ${max ? 1 : 0}u; r < ${count}u; r++) {`,
            `        let x = ${shader.load(`input0[base + ${offset}]`, x.dtype)};`,
            `        sum = ${combine("sum", element())};`,
            "    }",
            `    output0[o] = ${result("sum")};`,
            "}"
        );
        return { "source": shader.source(lines), "workgroups": main.workgroups, "count": results };
    }
    const gridX = Math.max(1, Math.min(results, shader.maxWorkgroups));
    const gridY = Math.max(1, Math.ceil(results / gridX));
    lines.push(
        "",
        `var<workgroup> partial: array<${type}, ${WORKGROUP}>;`,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let o = group.x + group.y * ${gridX}u;`,
        `    let valid = o < ${results}u;`,
        `    var sum = ${ZERO[type]};`,
        "    if (valid) {",
        `        let base = ${base};`,
        ...(max ? first().map((line) => `        ${line}`) : []),
        `        for (var r = local.x; r < ${count}u; r += ${WORKGROUP}u) {`,
        `            let x = ${shader.load(`input0[base + ${offset}]`, x.dtype)};`,
        `            sum = ${combine("sum", element())};`,
        "        }",
        "    }",
        ...treeCombine(combine),
        "    if (valid && local.x == 0u) {",
        `        output0[o] = ${result("partial[0]")};`,
        "    }",
        "}"
    );
    return { "source": shader.source(lines), "workgroups": [gridX, gridY, 1], "count": results };
}
