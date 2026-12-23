// What the kernels of lstm and gru (recurrent.js) share: the activations they calculate, the sizes
// and expressions of a node, the lines that open their shader and each time step, and the state's
// product with a column of the recurrent kernel.

import { gridFor } from "../wgsl/index.js";

// The most invocations of a workgroup: WebGPU's least limit.
export const INVOCATIONS = 256;
// The sums a column's product is split into, added at the end: one sum is a chain of as many
// dependent additions as units, which the GPU cannot overlap.
const SUMS = 4;

// The activations the kernels calculate, by name: WGSL of an f32 value, as the element-wise
// emitter's (wgsl/elementwise.js).
export const ACTIVATIONS = {
    "linear": (shader, x) => x,
    "relu": (shader, x) => shader.relu(x, "f32"),
    "sigmoid": (shader, x) => shader.sigmoid(x),
    "tanh": (shader, x) => shader.tanh(x)
};

/**
 * An lstm or gru node's sizes, with `shader`, and the WGSL its kernels use: { gru, batch, steps,
 * columns, units, grid, act(x), gateAct(x), stepAt(i), allowed, partAt(i, column) }: the
 * activations of a value, the step read `i`th, whether the mask keeps step t of sample b, and
 * the input's part of a column at the step read `i`th.
 */
export function sequenceOf(node, shader) {
    const gru = node.op === "gru";
    const { reverse, activation, recurrentActivation } = node.attrs;
    const [projected, recurrent] = node.inputs;
    const maskAt = gru ? 3 : 2;
    const [batch, steps, columns] = projected.shape;
    const stepAt = (i) => (reverse ? `${steps - 1}u - ${i}` : i);
    const maskIndex = node.inputs[maskAt].shape.length === 0 ? "0u" : `b * ${steps}u + t`;
    return {
        gru, batch, steps, columns,
        "units": recurrent.shape[0],
        "grid": gridFor(batch, 1, shader.maxWorkgroups),
        "act": (x) => ACTIVATIONS[activation](shader, x),
        "gateAct": (x) => ACTIVATIONS[recurrentActivation](shader, x),
        stepAt,
        "allowed": `${shader.load(`input${maskAt}[${maskIndex}]`, "bool")} != 0u`,
        "partAt": (i, column) => `input0[(b * ${steps}u + ${stepAt(i)}) * ${columns}u + ${column}]`
    };
}

/**
 * The lines of main() before its loop: the sample b (the workgroup's), the registers w0, ... of
 * column `column` of the recurrent kernel (a GRU's bias of it too), and the first step's part.
 */
export function headLines({ gru, batch, units, columns, grid, partAt }, column) {
    return [
        `    let b = group.x + group.y * ${grid.stride}u;`,
        `    if (b >= ${batch}u) {`,
        "        return;",
        "    }",
        ...Array.from({ "length": units }, (_, k) => `    let w${k} = input1[${k * columns}u + ${column}];`),
        ...(gru ? [`    let bias = input2[${column}];`] : []),
        `    var part = ${partAt("0u", column)};`
    ];
}

/**
 * The lines that open a time step: t, the step read `i`th; x, its part of column `column`; the
 * next step's part loaded ahead; and the state's product with the column (the registers), into
 * `product`, the state's elements read as `read(k)`: none at the first step, whose state is zeros.
 */
export function stepLines({ steps, units, stepAt, partAt }, column, read) {
    const sums = Math.min(SUMS, units);
    return [
        `        let t = ${stepAt("i")};`,
        "        let x = part;",
        `        if (i + 1u < ${steps}u) {`,
        `            part = ${partAt("(i + 1u)", column)};`,
        "        }",
        "        var product = 0.0;",
        "        if (i > 0u) {",
        ...Array.from({ "length": sums }, (_, s) => `            var s${s} = 0.0;`),
        ...Array.from({ "length": units }, (_, k) => `            s${k % sums} = fma(${read(k)}, w${k}, s${k % sums});`),
        `            product = ${sums === 4 ? "(s0 + s1) + (s2 + s3)" : Array.from({ "length": sums }, (_, s) => `s${s}`).join(" + ")};`,
        "        }"
    ];
}
