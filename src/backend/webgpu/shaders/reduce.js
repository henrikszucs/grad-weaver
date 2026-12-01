// The shader of reduceSum, reduceMean and reduceMax over any axes, with one invocation or one
// workgroup per result. Reductions with few, long results are split instead (reduce-split.js).

import { getDType } from "../../../core/dtype/index.js";
import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { gridFor, offsetExpression, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";

// The smallest value of a dtype, as a WGSL expression of its compute type: where reduceMax
// starts for an axis of size 0, as on the host. WGSL refuses an infinite constant, so
// -Infinity is made from bits and a value the shader computes (o & 0u is 0).
export function smallestOf(dtype, type) {
    const { kind, bits, signed } = getDType(dtype);
    if (kind === "float") {
        return "bitcast<f32>(0xff800000u | (o & 0u))";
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
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const strides = stridesOf(shape);
    const keptAxes = shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    const keptShape = keptAxes.map((axis) => shape[axis]);
    const reducedShape = reducedAxes.map((axis) => shape[axis]);
    return {
        "results": sizeOf(keptShape),
        "count": sizeOf(reducedShape),
        "base": offsetExpression(result, keptShape, keptAxes.map((axis) => strides[axis])),
        "offset": offsetExpression(element, reducedShape, reducedAxes.map((axis) => strides[axis]))
    };
}

// What a reduction of `count` elements stores for its sum: reduceMean divides it. A mean of
// nothing is 0 / 0, which is NaN, as on the host. WGSL refuses a NaN constant, so its bits are
// made from a value the shader computes (o & 0u is 0).
export function finishOf(op, count) {
    if (op !== "reduceMean") {
        return (sum) => sum;
    }
    return count === 0 ? () => "bitcast<f32>(0x7fc00000u | (o & 0u))" : (sum) => `${sum} / ${count}.0`;
}

/**
 * reduceSum, reduceMean and reduceMax over any axes. Short sums take one invocation per result;
 * long ones take a workgroup per result, whose invocations add every 256th element and then
 * combine their partial sums in workgroup memory.
 */
export function reduceShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const { results, count, base, offset } = reductionGeometry(x.shape, node.attrs.axes);
    const type = shader.computeOf(dtype);
    // reduceMax keeps the largest value so far, starting from the first element of the row
    // (taking it twice changes nothing), so that it needs no smallest value to start from.
    const max = node.op === "reduceMax";
    const combine = max ? (a, b) => shader.max(a, b, type) : (a, b) => `${a} + ${b}`;
    const finish = finishOf(node.op, count);
    const result = (sum) => shader.store(shader.round(finish(sum), dtype), dtype);
    const element = () => shader.widen("x", x.dtype, type);
    const first = () => [`let firstValue = ${shader.load("input0[base]", x.dtype)};`, `sum = ${shader.widen("firstValue", x.dtype, type)};`];
    const lines = shader.buffers([x.dtype], [dtype]);
    if (count <= WORKGROUP) {
        const grid = gridFor(results, WORKGROUP, shader.maxWorkgroups);
        let start = [`var sum = ${ZERO[type]};`];
        if (max) {
            start = count === 0 ? [`var sum = ${smallestOf(dtype, type)};`] : [`var sum = ${ZERO[type]};`, ...first()];
        }
        lines.push(
            "",
            `@compute @workgroup_size(${WORKGROUP})`,
            "fn main(@builtin(global_invocation_id) id: vec3u) {",
            `    let o = id.x + id.y * ${grid.stride}u;`,
            `    if (o >= ${results}u) {`,
            "        return;",
            "    }",
            `    let base = ${base};`,
            ...start.map((line) => `    ${line}`),
            `    for (var r = ${max ? 1 : 0}u; r < ${count}u; r++) {`,
            `        let x = ${shader.load(`input0[base + ${offset}]`, x.dtype)};`,
            `        sum = ${combine("sum", element())};`,
            "    }",
            `    output0[o] = ${result("sum")};`,
            "}"
        );
        return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": results };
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
        "    partial[local.x] = sum;",
        "    workgroupBarrier();",
        `    for (var width = ${WORKGROUP / 2}u; width > 0u; width = width / 2u) {`,
        "        if (local.x < width) {",
        `            partial[local.x] = ${combine("partial[local.x]", "partial[local.x + width]")};`,
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (valid && local.x == 0u) {",
        `        output0[o] = ${result("partial[0]")};`,
        "    }",
        "}"
    );
    return { "source": shader.source(lines), "workgroups": [gridX, gridY, 1], "count": results };
}
