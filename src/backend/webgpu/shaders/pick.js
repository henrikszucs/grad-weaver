// The shaders of indexSelect (slices along an axis picked by integer indices), indexAdd (slices
// added up into place along it, directly or along lists of each slice's indices), each the
// gradient of the other, and indexMax (their largest kept in place of the sum, by the same
// kernels). See ops/definitions/pick.js. A value is seen as [outer, along, inner] around the axis,
// as the reference kernels see it.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { perElement, shaderFor, ZERO } from "../wgsl/index.js";
import { listsPay } from "./gather.js";
import { foldAlongList, indexListsBytes, indexListsPasses, listedBuffers, rowOf, summed } from "./index-lists.js";
import { smallestOf } from "./reduce.js";

// What a result element keeps of the values whose index names its slice, as foldAlongList() takes
// them: their sum (indexAdd), or their largest from the dtype's smallest (indexMax; maxF32's rule:
// NaN wins, +0 over -0), which is what a slice no index names keeps.
function keptOf(node, shader, type) {
    if (node.op !== "indexMax") {
        return summed(type);
    }
    return { "name": "largest", "start": smallestOf(node.output.dtype, type, "i"), "take": (value) => `largest = ${shader.max("largest", value, type)};` };
}

// One invocation per result element, which copies its element of the slice its index names, as
// stored. A bad index gives zeros: the value of the dtype nearest to 0, as on the host.
export function indexSelectShader(node, target) {
    const shader = shaderFor(target);
    const [x, indices] = node.inputs;
    const { dtype } = node.output;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const count = indices.shape[0];
    const total = sizeOf(node.output.shape);
    const main = perElement(total, shader.maxWorkgroups);
    const index = rowOf(shader, indices.dtype, length);
    const zero = shader.store(shader.round(ZERO[shader.computeOf(dtype)], dtype), dtype);
    const lines = [
        ...shader.buffers([x.dtype, indices.dtype], [dtype]),
        "",
        ...main.lines,
        `    let index = ${shader.load(`input1[(i / ${inner}u) % ${count}u]`, indices.dtype)};`,
        `    if (${index.valid("index")}) {`,
        `        output0[i] = input0[((i / ${count * inner}u) * ${length}u + ${index.row("index")}) * ${inner}u + i % ${inner}u];`,
        "    } else {",
        `        output0[i] = ${zero};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": total };
}

// One invocation per result element, which looks at every index in order and takes in the values
// of those that name its slice (keptOf()). Exact for integers; its work grows with the indices
// times the result, as scatterAdd's does (gather.js): fine for few indices, slow for many, which
// indexAddListedPasses() is for. indexMax's too (indexMaxShader).
export function indexAddShader(node, target) {
    const shader = shaderFor(target);
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [, count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const total = sizeOf(node.output.shape);
    const main = perElement(total, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const index = rowOf(shader, indices.dtype, size);
    const kept = keptOf(node, shader, type);
    const lines = [
        ...shader.buffers([values.dtype, indices.dtype], [dtype]),
        "",
        ...main.lines,
        `    let slice = (i / ${inner}u) % ${size}u;`,
        `    let first = (i / ${size * inner}u) * ${count * inner}u + i % ${inner}u;`,
        `    var ${kept.name} = ${kept.start};`,
        `    for (var p = 0u; p < ${count}u; p++) {`,
        `        if (${index.named(shader.load("input1[p]", indices.dtype), "slice")}) {`,
        `            let v = ${shader.load(`input0[first + p * ${inner}u]`, values.dtype)};`,
        `            ${kept.take(shader.widen("v", values.dtype, type))}`,
        "        }",
        "    }",
        `    output0[i] = ${shader.store(shader.round(kept.name, dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": total };
}

/** indexMax as indexAdd, its largest kept in place of the sum. */
export const indexMaxShader = indexAddShader;

/** Whether indexAddListedPasses() is the faster kernel for a node of indexAdd or indexMax. */
export function indexAddListsPay(node) {
    return listsPay(node, node.inputs[1]);
}

/**
 * indexAdd along lists, as scatterAdd's (gather.js): indexListsPasses() (index-lists.js) link, for
 * each slice of the result, the positions whose index names it, then an invocation per result
 * element adds its values along its slice's list: the additions of indexAddShader() in the same
 * order, so the same results, while the work grows with the result's elements plus the values.
 * indexMax's too (indexMaxListedPasses), keeping the largest. Returns { passes, scratch }.
 */
export function indexAddListedPasses(node, target) {
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [, count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const total = sizeOf(node.output.shape);
    const shader = shaderFor(target);
    const main = perElement(total, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const kept = keptOf(node, shader, type);
    const lines = [
        ...listedBuffers(shader, values.dtype, dtype),
        "",
        ...main.lines,
        `    let first = (i / ${size * inner}u) * ${count * inner}u + i % ${inner}u;`,
        ...foldAlongList(shader, kept, `(i / ${inner}u) % ${size}u`, size, count, (p) => `input1[first + ${p} * ${inner}u]`, values.dtype, type),
        `    output0[i] = ${shader.store(shader.round(kept.name, dtype), dtype)};`,
        "}"
    ];
    return {
        "passes": [...indexListsPasses(target, indices, size, 1), { "source": shader.source(lines), "workgroups": main.workgroups, "count": total, "inputs": [0] }],
        "scratch": indexListsBytes(size, count)
    };
}

/** indexMax along lists, as indexAdd. */
export const indexMaxListedPasses = indexAddListedPasses;
