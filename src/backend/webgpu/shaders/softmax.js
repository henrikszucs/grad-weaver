// The kernels of the composite ops softmax and logSoftmax (ops/definitions/composite/softmax.js),
// for float32: one of an invocation per row (many long rows of neighbours in bands), and one of a workgroup per
// row, for long rows. They
// calculate in f32 in their own order, which is within the precision promised on a GPU of the
// decomposition. Other dtypes are lowered to the decomposition by the compiler.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { gridFor, perElement, rowBands, shaderFor, treeCombine, WORKGROUP } from "../wgsl/index.js";

/**
 * softmax and logSoftmax: one invocation per row along the axis, which finds the largest value,
 * adds up the exps of the shifted values, and writes the results. Many long rows of
 * neighbours in bands (rowBands()). Returns { passes, scratch }.
 */
export function softmaxRowsPasses(node, target) {
    const { length, inner, rows } = rowsOf(node);
    return { "passes": rowBands(rows, length, inner).map(([first, count]) => softmaxShader(node, target, first, count)), "scratch": 0 };
}

// The pass of softmaxRowsPasses() for `count` rows from `first` on.
function softmaxShader(node, target, first, count) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { length, inner } = rowsOf(node);
    const main = perElement(count, shader.maxWorkgroups, "r", [], first);
    const exp = (x) => shader.math("expF32", x);
    const result = node.op === "logSoftmax" ? "shifted - logSum" : `${exp("shifted")} / sum`;
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        ...main.lines,
        `    let base = (r / ${inner}u) * ${length * inner}u + r % ${inner}u;`,
        "    var largest = input0[base];",
        `    for (var k = 1u; k < ${length}u; k++) {`,
        `        largest = ${shader.max("largest", `input0[base + k * ${inner}u]`, "f32")};`,
        "    }",
        "    var sum = 0.0;",
        `    for (var k = 0u; k < ${length}u; k++) {`,
        `        sum += ${exp(`input0[base + k * ${inner}u] - largest`)};`,
        "    }",
        `    let logSum = ${shader.math("logF32", "sum")};`,
        `    for (var k = 0u; k < ${length}u; k++) {`,
        `        let at = base + k * ${inner}u;`,
        "        let shifted = input0[at] - largest;",
        `        output0[at] = ${result};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

// The rows softmax takes along its axis: how many, how long, and how far apart a row's values are.
function rowsOf(node) {
    const [x] = node.inputs;
    const along = normalizeAxis(node.attrs.axis, x.shape.length);
    const length = x.shape[along];
    return { length, "inner": sizeOf(x.shape.slice(along + 1)), "rows": length === 0 ? 0 : sizeOf(x.shape) / length };
}

// From this length on a workgroup per row pays, where a row's values are neighbours (or nearly) or
// the rows are few: measured by tests/bench/kernels/large-kernels.mjs. Among many rows far apart, an
// invocation per row reads beside its neighbours already.
const LONG_ROW = 256;
const NEAR = 4;
const FEW_ROWS = 1024;

/** Whether softmaxSharedShader() is the faster kernel for a node. */
export function softmaxSharedPays(node) {
    const { length, inner, rows } = rowsOf(node);
    return length >= LONG_ROW && (inner <= NEAR || rows <= FEW_ROWS);
}

/**
 * softmax and logSoftmax of long rows: a workgroup per row, whose invocations take every
 * WORKGROUP-th value each, so that neighbours read neighbouring memory, and add up the row's
 * largest value and its sum of exps in trees in workgroup memory. softmax stores each exp in the
 * result and divides it by the sum afterwards, so that it is calculated once.
 */
export function softmaxSharedShader(node, target) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { length, inner, rows } = rowsOf(node);
    const grid = gridFor(rows, 1, shader.maxWorkgroups);
    const exp = (x) => shader.math("expF32", x);
    const log = node.op === "logSoftmax";
    // A row's values, each invocation its own. A workgroup past the last row (the grid has more
    // than there are rows where they do not fit one dimension) reads and writes nothing.
    const each = (body, first = []) => [
        "    if (valid) {",
        ...first.map((line) => `        ${line}`),
        `        for (var k = local.x; k < ${length}u; k += ${WORKGROUP}u) {`,
        `            let at = base + k * ${inner}u;`,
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
        `    let r = group.x + group.y * ${grid.stride}u;`,
        `    let valid = r < ${rows}u;`,
        `    let base = (r / ${inner}u) * ${length * inner}u + r % ${inner}u;`,
        "    var sum = 0.0;",
        // An invocation past the row's end has no value of its own: it starts from the row's last, which changes nothing.
        ...each([`sum = ${shader.max("sum", "input0[at]", "f32")};`], [`sum = input0[base + min(local.x, ${Math.max(length, 1) - 1}u) * ${inner}u];`]),
        ...treeCombine((a, b) => shader.max(a, b, "f32")),
        "    let largest = partial[0];",
        "    workgroupBarrier();",
        "    sum = 0.0;",
        ...each(log ? [`sum += ${exp("input0[at] - largest")};`] : [`let e = ${exp("input0[at] - largest")};`, "output0[at] = e;", "sum += e;"]),
        ...treeCombine((a, b) => `${a} + ${b}`),
        "    let total = partial[0];",
        ...(log ? [`    let logSum = ${shader.math("logF32", "total")};`] : []),
        ...each([log ? "output0[at] = input0[at] - largest - logSum;" : "output0[at] = output0[at] / total;"]),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": rows };
}
