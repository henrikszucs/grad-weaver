// What the kernels of lstm and gru (recurrent.js) and of their gradients (recurrent-grad.js) share:
// the sizes and expressions of a node (its activations those of recurrent-activations.js), the
// columns an invocation takes, the parts a long sequence is walked in, and the lines that open the
// forward kernel's shader and each of its time steps, with the state's product with the columns.

import { getDType } from "../../../core/dtype/index.js";
import { gridFor } from "../wgsl/index.js";
import { ACTIVATIONS } from "./recurrent-activations.js";

// The most invocations of a workgroup: WebGPU's least limit.
export const INVOCATIONS = 256;
// The most units the kernels take. An invocation holds its first column of the recurrent kernel in
// registers, and of more than 256 columns (an LSTM of more than 64 units, a GRU of more than 85)
// reads its second from memory at each step. Of more units no column fits in registers: the kernels
// then read the whole recurrent kernel from memory at each step, once a sample, and trained slower
// than the decomposition, a product of all samples a step (step 4 of
// docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md).
export const UNITS = 128;
// The sums a column's product is split into, added at the end: one sum is a chain of as many
// dependent additions as units, which the GPU cannot overlap.
export const SUMS = 4;
// The most time steps a kernel walks in one dispatch: a longer sequence is walked in parts, a
// dispatch each, so that none runs past a driver's timeout (Windows' 2 seconds; a step takes about
// a microsecond of an RTX 3090). A device's target may set fewer (stepsPerDispatch), as the tests
// do to cut short sequences into parts.
const STEPS_PER_DISPATCH = 4096;

/**
 * The columns of the gates an invocation takes, and the invocations of a workgroup, for `columns`:
 * { each, invocations }. Invocation j takes columns j, j + invocations, ...: a warp's columns side
 * by side, so that its reads of a row of the recurrent kernel are one.
 */
export function widthOf(columns) {
    const each = Math.ceil(columns / INVOCATIONS);
    return { each, "invocations": Math.ceil(columns / each) };
}

/**
 * The sizes of an lstm, gru, lstmGrad or gruGrad node, with `shader`, and the WGSL its kernels
 * use: { gru, batch, steps, columns, units, states, reverse, activation, recurrentActivation, half,
 * grid, each, invocations, exact, sums, narrow(x), act(x), gateAct(x), stepAt(i), before(t),
 * columnAt(m) }: the dtype the state's products calculate in where it is 16 bits (a precision
 * plan's `productDType`; else null), the columns an invocation takes (widthOf()), whether they
 * divide evenly, whether the gradient reads each activation's x, the gate's sum, rather than its
 * value (`sum` of recurrent-activations.js: { activation, recurrentActivation }), a value rounded to
 * `half` (itself where that is null), the activations of a value (activationLines()), the step read
 * `i`th, the step read before step t (where t is not the first read), and the invocation's mth
 * column (j, then c1, which columnLines() declares).
 */
export function recurrentSizes(node, shader) {
    const gru = node.op.startsWith("gru");
    const { reverse, activation, recurrentActivation, productDType } = node.attrs;
    const [batch, steps, columns] = node.inputs[0].shape;
    const units = node.inputs[1].shape[0];
    const { each, invocations } = widthOf(columns);
    const products = productDType === null ? null : getDType(productDType).name;
    const half = products === "float16" || products === "bfloat16" ? products : null;
    return {
        gru, batch, steps, columns, units, reverse, activation, recurrentActivation, half, each, invocations,
        "states": gru ? 1 : 2,
        "exact": each * invocations === columns,
        "grid": gridFor(batch, 1, shader.maxWorkgroups),
        "sums": { "activation": ACTIVATIONS[activation].sum, "recurrentActivation": ACTIVATIONS[recurrentActivation].sum },
        "narrow": (x) => (half === null ? x : shader.round(x, half)),
        "act": (x) => `activationOf(${x})`,
        "gateAct": (x) => `gateActivationOf(${x})`,
        "stepAt": (i) => (reverse ? `${steps - 1}u - (${i})` : i),
        "before": (t) => (reverse ? `${t} + 1u` : `${t} - 1u`),
        "columnAt": (m) => (m === 0 ? "j" : `c${m}`)
    };
}

/**
 * The workgroups a multiprocessor of "cuda" should fit (writePtx()'s occupancy) of a kernel of
 * several columns an invocation: one, so that ptxas gives each invocation the registers to hold its
 * first column and to load the others' weights several at a time. Left to choose, it kept the walk
 * back of a GRU of 128 units to 168 registers, room for two workgroups of 192, and loaded each
 * weight just before its fma(): three times as slow. Of a column an invocation, its own choice.
 */
export const occupancyOf = ({ each }) => (each > 1 ? 1 : null);

/** The invocation's columns' numbers: 0, ..., each - 1. */
export const mineOf = ({ each }) => Array.from({ "length": each }, (_, m) => m);

/**
 * The lines that declare an invocation's columns but its first (c1, ...): where the columns do not
 * divide evenly, the last of an invocation of the last ones is past the last column, reads the last
 * column's values and keeps its own (guarded()).
 */
export const columnLines = ({ each, invocations, columns, exact }) => Array.from({ "length": each - 1 }, (_, n) => {
    const m = n + 1;
    return `    let c${m} = ${exact || m < each - 1 ? `j + ${m * invocations}u` : `min(j + ${m * invocations}u, ${columns - 1}u)`};`;
});

/** `lines` of the invocation's mth column, indented by `indent`, kept from a column past the last. */
export function guarded({ each, invocations, columns, exact }, m, lines, indent) {
    if (exact || m < each - 1) {
        return lines.map((line) => indent + line);
    }
    return [`${indent}if (j + ${m * invocations}u < ${columns}u) {`, ...lines.map((line) => `${indent}    ${line}`), `${indent}}`];
}

/** The sum of split sums named `name`0, ..., of `sums` of them. */
export const added = (name, sums) => (sums === 4 ? `(${name}0 + ${name}1) + (${name}2 + ${name}3)` : Array.from({ "length": sums }, (_, s) => `${name}${s}`).join(" + "));

/**
 * The parts a kernel walks `steps` time steps in, on `target`: { size, count }, at most `size` steps
 * each. Every part is a dispatch of the same shader, which tells them apart by their workgroups
 * along z: part p's dispatch has p + 1 of them, of which the last works and the others return.
 */
export function partsOf(steps, target) {
    const size = Math.max(1, Math.min(steps, target.stepsPerDispatch ?? STEPS_PER_DISPATCH));
    return { size, "count": Math.ceil(steps / size) };
}

/** The workgroups of each part's dispatch (partsOf()), from those of one: [x, y, part + 1]. */
export const partWorkgroups = ([x, y], { count }) => Array.from({ "length": count }, (_, part) => [x, y, part + 1]);

/**
 * An lstm or gru node's sizes (recurrentSizes()), with `shader` for a device of `target`, and the
 * WGSL of its forward kernel: copied, whether it reads the recurrent kernel of 16-bit products from
 * a copy rounded to them (the target's `roundedCopy`: "vulkan"'s, whose compiler took the kernel
 * twice as long rounding the registers as it loads them; WebGPU's took longer from the copy);
 * allowed, whether the mask keeps step t of sample b; partAt(i, column), the input's part of a column
 * at the step read `i`th; and weightAt(index), the recurrent kernel's value at an index as the
 * products take it: rounded to their 16 bits where they are, or read from its copy.
 */
export function sequenceOf(node, shader, target) {
    const sizes = recurrentSizes(node, shader);
    const { gru, steps, columns, half, narrow, stepAt } = sizes;
    const copied = half !== null && target.roundedCopy === true;
    const maskAt = gru ? 3 : 2;
    const maskIndex = node.inputs[maskAt].shape.length === 0 ? "0u" : `b * ${steps}u + t`;
    return {
        ...sizes,
        copied,
        "allowed": `${shader.load(`input${maskAt}[${maskIndex}]`, "bool")} != 0u`,
        "partAt": (i, column) => `input0[(b * ${steps}u + ${stepAt(i)}) * ${columns}u + ${column}]`,
        "weightAt": (index) => (copied ? `scratch[${index}]` : narrow(`input1[${index}]`))
    };
}

/**
 * The lines of main() before its loop: the sample b (the workgroup's), and of `parts` (partsOf())
 * more than one, the part's first step read and the step after its last (start and end; the
 * workgroups of the other parts return); the invocation's columns; the registers w0, ... of its
 * first column of the recurrent kernel (weightAt()); a GRU's bias of each column; and the part's
 * first step's part of the input of each column (part0, ...).
 */
export function headLines(sequence, { size, count }) {
    const { gru, batch, steps, units, columns, grid, partAt, weightAt, columnAt } = sequence;
    const mine = mineOf(sequence);
    return [
        `    let b = group.x + group.y * ${grid.stride}u;`,
        `    if (b >= ${batch}u${count > 1 ? " || group.z + 1u < groups.z" : ""}) {`,
        "        return;",
        "    }",
        ...(count > 1 ? [`    let start = (groups.z - 1u) * ${size}u;`, `    let end = min(start + ${size}u, ${steps}u);`] : []),
        ...columnLines(sequence),
        ...Array.from({ "length": units }, (_, k) => `    let w${k} = ${weightAt(`${k * columns}u + j`)};`),
        ...(gru ? mine.map((m) => `    let bias${m} = input2[${columnAt(m)}];`) : []),
        ...mine.map((m) => `    var part${m} = ${partAt(count > 1 ? "start" : "0u", columnAt(m))};`)
    ];
}

/**
 * The lines that open a time step: t, the step read `i`th; x0, ..., its part of each of the
 * invocation's columns; the next step's parts loaded ahead; and the state's product with each
 * column, into product0, ...: none at the first step, whose state is zeros. The first column's
 * weights are the registers; the second's are read from memory, SUMS rows of the recurrent kernel an
 * iteration of a loop, in SUMS sums as the registers' are (weightAt()). Where the products are 16
 * bits, as the op's decomposition has them: the state rounded to them (`held`, which the step before
 * wrote), the weights too (their copy), and each product's sum.
 */
export function stepLines(sequence) {
    const { steps, units, columns, half, narrow, stepAt, partAt, weightAt, columnAt } = sequence;
    const sums = Math.min(SUMS, units);
    const mine = mineOf(sequence);
    const whole = units - (units % sums);
    const weight = (m, k) => weightAt(`${k} * ${columns}u + ${columnAt(m)}`);
    const state = half === null ? "state" : "held";
    return [
        `        let t = ${stepAt("i")};`,
        ...mine.map((m) => `        let x${m} = part${m};`),
        `        if (i + 1u < ${steps}u) {`,
        ...mine.map((m) => `            part${m} = ${partAt("(i + 1u)", columnAt(m))};`),
        "        }",
        ...mine.map((m) => `        var product${m} = 0.0;`),
        "        if (i > 0u) {",
        ...Array.from({ "length": sums }, (_, s) => `            var s${s} = 0.0;`),
        ...Array.from({ "length": units }, (_, k) => `            s${k % sums} = fma(${state}[${k}], w${k}, s${k % sums});`),
        `            product0 = ${narrow(added("s", sums))};`,
        ...mine.slice(1).flatMap((m) => [
            ...Array.from({ "length": sums }, (_, s) => `            var r${m}_${s} = 0.0;`),
            `            for (var k = 0u; k < ${whole}u; k += ${sums}u) {`,
            ...Array.from({ "length": sums }, (_, s) => `                let v${s} = ${weight(m, `(k + ${s}u)`)};`),
            ...Array.from({ "length": sums }, (_, s) => `                r${m}_${s} = fma(${state}[k + ${s}u], v${s}, r${m}_${s});`),
            "            }",
            ...Array.from({ "length": units - whole }, (_, n) => `            r${m}_${(whole + n) % sums} = fma(${state}[${whole + n}], ${weight(m, `${whole + n}u`)}, r${m}_${(whole + n) % sums});`),
            `            product${m} = ${narrow(added(`r${m}_`, sums))};`
        ]),
        "        }"
    ];
}
