// The shaders of gather (rows of a table picked by integer indices) and scatterAdd (rows added
// up into a table, directly or along lists of each row's indices), each the gradient of the
// other. See ops/definitions/gather.js.

import { sizeOf } from "../../../core/graph/shape.js";
import { perElement, Shader, ZERO } from "../wgsl/index.js";

// The row an index names, and whether it names one, for an index held as i32 or u32 (narrower
// integers are held in those). An index that names no row picks zeros and adds nothing (see
// ops/definitions/gather.js). indexSelect and indexAdd use it too (pick.js), for slices.
export function rowOf(shader, indexDType, rows) {
    return shader.computeOf(indexDType) === "i32"
        ? { "valid": (index) => `(${index} >= 0i && ${index} < ${rows}i)`, "row": (index) => `u32(max(${index}, 0i))`, "named": (index, row) => `${index} == i32(${row})` }
        : { "valid": (index) => `(${index} < ${rows}u)`, "row": (index) => index, "named": (index, row) => `${index} == ${row}` };
}

// One invocation per result element. Rows are copied as they are stored. A bad index gives
// zeros: the value of the dtype nearest to 0, as on the host (a codebook may lack 0).
export function gatherRowsShader(node, target) {
    const shader = new Shader(target);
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
        `    let index = input1[i / ${width}u];`,
        `    if (${index.valid("index")}) {`,
        `        output0[i] = input0[${index.row("index")} * ${width}u + i % ${width}u];`,
        "    } else {",
        `        output0[i] = ${zero};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

// One invocation per result element, which looks at every index in order and adds the values of
// those that name its row. Simple, and exact for integers, but its work grows with the result's
// elements times the indices: fine for small tables, slow for large vocabularies, which
// scatterAddListedPasses() is for.
export function scatterAddShader(node, target) {
    const shader = new Shader(target);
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
        `        if (${index.named("input0[p]", "row")}) {`,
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
// for their pass (tests/bench/large-kernels.mjs).
const LISTS_PAY = 2 ** 20;
const NONE = "0xffffffffu";

/** Whether scatterAddListedPasses() is the faster kernel for a node. */
export function scatterAddListsPay(node) {
    return sizeOf(node.output.shape) * sizeOf(node.inputs[0].shape) >= LISTS_PAY;
}

/**
 * scatterAdd along lists, in two passes. The first takes an invocation per row of the table, which
 * looks at every index once and links those that name its row, in their order, in scratch memory:
 * the row's first position (at the row), and after each position the row's next (at rows +
 * position), `NONE` where there is none. The second takes an invocation per result element, which
 * adds its values along its row's list: the additions of scatterAddShader() in the same order, so
 * the same results, while its work grows with the result's elements plus the values, and the
 * first pass's with rows times indices. Returns { passes, scratch }.
 */
export function scatterAddListedPasses(node, target) {
    const [indices, values] = node.inputs;
    const { dtype } = node.output;
    const { rows } = node.attrs;
    const positions = sizeOf(indices.shape);
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const count = sizeOf(node.output.shape);
    const lists = new Shader(target);
    const listing = perElement(rows, lists.maxWorkgroups, "row");
    const index = rowOf(lists, indices.dtype, rows);
    const linked = [
        `@group(0) @binding(0) var<storage, read> input0: array<${lists.layout(indices.dtype).storage}>;`,
        "@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;",
        "",
        ...listing.lines,
        `    var last = ${NONE};`,
        `    for (var p = 0u; p < ${positions}u; p++) {`,
        `        if (${index.named("input0[p]", "row")}) {`,
        `            if (last == ${NONE}) {`,
        "                scratch[row] = p;",
        "            } else {",
        `                scratch[${rows}u + last] = p;`,
        "            }",
        "            last = p;",
        "        }",
        "    }",
        `    if (last == ${NONE}) {`,
        `        scratch[row] = ${NONE};`,
        "    } else {",
        `        scratch[${rows}u + last] = ${NONE};`,
        "    }",
        "}"
    ];
    const shader = new Shader(target);
    const main = perElement(count, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const summed = [
        `@group(0) @binding(0) var<storage, read> input1: array<${shader.layout(values.dtype).storage}>;`,
        "@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;",
        `@group(0) @binding(2) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        ...main.lines,
        `    let column = i % ${width}u;`,
        `    var sum = ${ZERO[type]};`,
        // A list is at most as long as the indices: the bound keeps the loop finite whatever the memory holds.
        `    var p = scratch[i / ${width}u];`,
        `    for (var n = 0u; n < ${positions}u && p != ${NONE}; n++) {`,
        `        let v = ${shader.load(`input1[p * ${width}u + column]`, values.dtype)};`,
        `        sum += ${shader.widen("v", values.dtype, type)};`,
        `        p = scratch[${rows}u + p];`,
        "    }",
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return {
        "passes": [
            { "source": lists.source(linked), "workgroups": listing.workgroups, "count": rows, "inputs": [0], "result": false },
            { "source": shader.source(summed), "workgroups": main.workgroups, count, "inputs": [1] }
        ],
        "scratch": 4 * Math.max(rows + positions, 1)
    };
}
