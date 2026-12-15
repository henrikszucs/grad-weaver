// The shaders of indexSelect (slices along an axis picked by integer indices) and indexAdd (slices
// added up into place along it, directly or along lists of each slice's indices), each the
// gradient of the other. See ops/definitions/pick.js. A
// value is seen as [outer, along, inner] around the axis, as the reference kernels see it.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { perElement, shaderFor, ZERO } from "../wgsl/index.js";
import { indexListsBytes, indexListsPass, listedBuffers, listsPay, rowOf, sumAlongList } from "./gather.js";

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

// One invocation per result element, which looks at every index in order and adds the values of
// those that name its slice. Exact for integers; its work grows with the indices times the result,
// as scatterAdd's does (gather.js): fine for few indices, slow for many, which
// indexAddListedPasses() is for.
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
    const lines = [
        ...shader.buffers([values.dtype, indices.dtype], [dtype]),
        "",
        ...main.lines,
        `    let slice = (i / ${inner}u) % ${size}u;`,
        `    let first = (i / ${size * inner}u) * ${count * inner}u + i % ${inner}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var p = 0u; p < ${count}u; p++) {`,
        `        if (${index.named(shader.load("input1[p]", indices.dtype), "slice")}) {`,
        `            let v = ${shader.load(`input0[first + p * ${inner}u]`, values.dtype)};`,
        `            sum += ${shader.widen("v", values.dtype, type)};`,
        "        }",
        "    }",
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": total };
}

/** Whether indexAddListedPasses() is the faster kernel for a node. */
export function indexAddListsPay(node) {
    return listsPay(node, node.inputs[1]);
}

/**
 * indexAdd along lists, in two passes, as scatterAdd's (gather.js): indexListsPass() links, for
 * each slice of the result, the positions whose index names it, then an invocation per result
 * element adds its values along its slice's list: the additions of indexAddShader() in the same
 * order, so the same results, while its work grows with the result's elements plus the values,
 * and the first pass's with the slices times the indices. Returns { passes, scratch }.
 */
export function indexAddListedPasses(node, target) {
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [, count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const total = sizeOf(node.output.shape);
    const shader = shaderFor(target);
    const main = perElement(total, shader.maxWorkgroups);
    const summed = [
        ...listedBuffers(shader, values.dtype, dtype),
        "",
        ...main.lines,
        `    let first = (i / ${size * inner}u) * ${count * inner}u + i % ${inner}u;`,
        ...sumAlongList(shader, `(i / ${inner}u) % ${size}u`, size, count, (p) => `input1[first + ${p} * ${inner}u]`, values.dtype, shader.computeOf(dtype)),
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return {
        "passes": [indexListsPass(target, indices, size, 1), { "source": shader.source(summed), "workgroups": main.workgroups, "count": total, "inputs": [0] }],
        "scratch": indexListsBytes(size, count)
    };
}
