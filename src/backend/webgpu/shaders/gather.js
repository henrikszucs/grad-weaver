// The shaders of gather (rows of a table picked by integer indices) and scatterAdd (rows added
// up into a table, directly or along lists of each row's indices), each the gradient of the
// other. See ops/definitions/gather.js.

import { sizeOf } from "../../../core/graph/shape.js";
import { perElement, shaderFor, ZERO } from "../wgsl/index.js";
import { indexListsBytes, indexListsPasses, listedBuffers, rowOf, sumAlongList } from "./index-lists.js";

// One invocation per result element. Rows are copied as they are stored. A bad index gives
// zeros: the value of the dtype nearest to 0, as on the host (a codebook may lack 0).
export function gatherRowsShader(node, target) {
    const shader = shaderFor(target);
    const [x, indices] = node.inputs;
    const { dtype } = node.output;
    const rows = x.shape[0];
    const width = sizeOf(x.shape.slice(1));
    const count = sizeOf(node.output.shape);
    const main = perElement(count, shader.maxWorkgroups);
    const index = rowOf(shader, indices.dtype, rows);
    const zero = shader.store(shader.round(ZERO[shader.computeOf(dtype)], dtype), dtype);
    const lines = [
        ...shader.buffers([x.dtype, indices.dtype], [dtype]),
        "",
        ...main.lines,
        `    let index = ${shader.load(`input1[i / ${width}u]`, indices.dtype)};`,
        `    if (${index.valid("index")}) {`,
        `        output0[i] = input0[${index.row("index")} * ${width}u + i % ${width}u];`,
        "    } else {",
        `        output0[i] = ${zero};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

/**
 * classValue of float values and integer targets (ops/definitions/composite/class-value.js): one
 * invocation per target, which reads its class's value, plus 0 as the decomposition's sum adds
 * the other classes' zeros (-0 becomes 0); 0 where the target names no class.
 */
export function classValueShader(node, target) {
    const shader = shaderFor(target);
    const [values, targets] = node.inputs;
    const { dtype } = node.output;
    const classes = values.shape.at(-1);
    const main = perElement(sizeOf(node.output.shape), shader.maxWorkgroups);
    const index = rowOf(shader, targets.dtype, classes);
    const type = shader.computeOf(dtype);
    const lines = [
        ...shader.buffers([values.dtype, targets.dtype], [dtype]),
        "",
        ...main.lines,
        `    let named = ${shader.load("input1[i]", targets.dtype)};`,
        `    var value = ${ZERO[type]};`,
        `    if (${index.valid("named")}) {`,
        `        value = ${shader.widen(shader.load(`input0[i * ${classes}u + ${index.row("named")}]`, values.dtype), values.dtype, type)} + ${ZERO[type]};`,
        "    }",
        `    output0[i] = ${shader.store(shader.round("value", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": sizeOf(node.output.shape) };
}

// One invocation per result element, which looks at every index in order and adds the values of
// those that name its row. Simple, and exact for integers, but its work grows with the result's
// elements times the indices: fine for small tables, slow for large vocabularies, which
// scatterAddListedPasses() is for.
export function scatterAddShader(node, target) {
    const shader = shaderFor(target);
    const [indices, values] = node.inputs;
    const { dtype } = node.output;
    const positions = sizeOf(indices.shape);
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const count = sizeOf(node.output.shape);
    const main = perElement(count, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const index = rowOf(shader, indices.dtype, node.attrs.rows);
    const lines = [
        ...shader.buffers([indices.dtype, values.dtype], [dtype]),
        "",
        ...main.lines,
        `    let row = i / ${width}u;`,
        `    let column = i % ${width}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var p = 0u; p < ${positions}u; p++) {`,
        `        if (${index.named(shader.load("input0[p]", indices.dtype), "row")}) {`,
        `            let v = ${shader.load(`input1[p * ${width}u + column]`, values.dtype)};`,
        `            sum += ${shader.widen("v", values.dtype, type)};`,
        "        }",
        "    }",
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

// From this many looks at an index on (the result's elements times the indices), the lists pay
// for their pass (tests/bench/kernels/large-kernels.mjs).
const LISTS_PAY = 2 ** 20;

/** Whether lists pay for a node whose direct kernel looks at each of `indices` for every result element. */
export function listsPay(node, indices) {
    return sizeOf(node.output.shape) * sizeOf(indices.shape) >= LISTS_PAY;
}

/** Whether scatterAddListedPasses() is the faster kernel for a node. */
export function scatterAddListsPay(node) {
    return listsPay(node, node.inputs[0]);
}

/**
 * scatterAdd along lists: indexListsPasses() (index-lists.js) link each row's positions, then an
 * invocation per result element adds its values along its row's list: the additions of
 * scatterAddShader() in the same order, so the same results, while the work grows with the
 * result's elements plus the values. Returns { passes, scratch }.
 */
export function scatterAddListedPasses(node, target) {
    const [indices, values] = node.inputs;
    const { dtype } = node.output;
    const { rows } = node.attrs;
    const positions = sizeOf(indices.shape);
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const count = sizeOf(node.output.shape);
    const shader = shaderFor(target);
    const main = perElement(count, shader.maxWorkgroups);
    const summed = [
        ...listedBuffers(shader, values.dtype, dtype),
        "",
        ...main.lines,
        `    let column = i % ${width}u;`,
        ...sumAlongList(shader, `i / ${width}u`, rows, positions, (p) => `input1[${p} * ${width}u + column]`, values.dtype, shader.computeOf(dtype)),
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return {
        "passes": [...indexListsPasses(target, indices, rows, 0), { "source": shader.source(summed), "workgroups": main.workgroups, count, "inputs": [1] }],
        "scratch": indexListsBytes(rows, positions)
    };
}
