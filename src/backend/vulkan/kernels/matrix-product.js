// matmul and matmulTransposed of bfloat16 or float16 matrices on the GPU's matrix units, on a
// device opened with them (its target's bfloat16Matrix or cooperativeMatrix): the template of
// matrix-template.js, with the loads of matrices that lie row by row in their buffers, either one
// transposed (matmulTransposed's matrices with their two axes swapped), batched or not. An operand
// whose rows in memory are not of a multiple of 8 values (GPT-2's 50,257 scores a row) is loaded a
// value at a time, its 8 values packed into a vec4 as they go into workgroup memory: its rows'
// starts are not 16-byte aligned. Workgroups go along the smaller operand first, so that the larger
// is read once (L2 keeps the smaller): GPT-2's scores, 4,096 x 768 x 50,257, read their table of
// 77 MB once, not once for each 64 of the rows (8.0 ms to 5.2).

import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { layoutOf } from "../dtypes.js";
import { matricesPasses, partsOf } from "./matrix-passes.js";
import { BK, BM, BN, MAX_WORKGROUPS, SUBGROUP, tileOf } from "./matrix-template.js";

// Whether `axes` (null: none) transposes a stored operand of `rank` dimensions as a product reads
// it: true where it swaps its matrices' two axes, false for none, null for another order.
function swapOf(axes, rank) {
    const order = axes === null || axes === undefined ? null : transposeAxes(axes, rank);
    if (order === null || order.every((axis, index) => axis === index)) {
        return false;
    }
    const leading = order.slice(0, -2).every((axis, index) => axis === index);
    return leading && order.at(-2) === rank - 1 && order.at(-1) === rank - 2 ? true : null;
}

// The product's sizes: `count` products of [M, K] and [K, N], B's one for all unless batched, and
// whether each operand is stored transposed (null: in an order the kernel does not read; a batch
// of A's transposed matrices times one B, whose rows would be taken as one matrix, too).
function sizesOf(node) {
    const [a, b] = node.inputs;
    const transposedRows = swapOf(node.attrs.axesA, a.shape.length) === true && a.shape.length > 2 && b.shape.length === 2;
    const [aT, bT] = [transposedRows ? null : swapOf(node.attrs.axesA, a.shape.length), swapOf(node.attrs.axesB, b.shape.length)];
    const read = (shape, swapped) => (swapped ? [...shape.slice(0, -2), shape.at(-1), shape.at(-2)] : shape);
    const { count, rows, inner, columns, batched } = productLayout(read(a.shape, aT), read(b.shape, bT));
    return { count, batched, "M": rows, "K": inner, "N": columns, aT, bT };
}

// The function that loads 8 values of an operand's buffer of 16-bit words from `at` as a vec4,
// the values from `count` on zero, for an operand whose rows are not aligned to vec4s: each read
// from inside the buffer (its last word `last`), then chosen, so that the 8 loads go out together
// (each under its condition, "cuda" waited for them one by one: GPT-2's scores' gradient took
// 7.8 ms, "vulkan"'s 6.4).
function wordsOf(input, last) {
    return [
        `fn vectorOf${input}(at: u32, count: u32) -> vec4<u32> {`,
        ...Array.from({ "length": 8 }, (_, j) => `    let value${j} = select(0u, u32(input${input}[min(at + ${j}u, ${last}u)]), ${j}u < count);`),
        `    return vec4<u32>(${[0, 2, 4, 6].map((j) => `value${j} | (value${j + 1} << 16u)`).join(", ")});`,
        "}"
    ];
}

// An operand of the product (matrix-template.js; conv-matrices.js reads kernels so): its tile, the
// matrix's lines (`linesTotal`) and values a line (`valuesTotal`), where a tile starts across the
// sum (`start`), and the values an index of its buffer takes (8, a vec4's, where its rows are
// aligned to them; else 1).
export function operandOf(name, { M, K, N, aT, bT, batched, count = 1 }) {
    // A stored as [M, K] has the sum along its lines' values; B as [K, N] along its lines.
    const [total, kLines] = name === "a" ? [M, aT] : [N, !bT];
    const tile = tileOf(name, kLines, N);
    const [linesTotal, valuesTotal] = kLines ? [K, total] : [total, K];
    const unit = valuesTotal % 8 === 0 ? 8 : 1;
    const input = name === "a" ? 0 : 1;
    const start = name === "a" ? "row0" : "col0";
    const base = name === "a" || batched ? `product * ${(linesTotal * valuesTotal) / unit}u` : "0u";
    // The bounds checked only where the sizes are not of the tiles: a load past the end of the sum,
    // where it is a multiple of BK, is never used, and reads inside the buffer (its last vec4 `last`).
    const [lineChecked, valueChecked] = kLines ? [K % BK !== 0, total % tile.values !== 0] : [total % tile.lines !== 0, K % BK !== 0];
    const last = ((name === "a" || batched ? count : 1) * linesTotal * valuesTotal) / unit - 1;
    return {
        ...tile, unit,
        "binding": unit === 8 ? "vec4<u32>" : "u16",
        "helpers": unit === 8 ? [] : wordsOf(input, last),
        "safe": true,
        "places": (l) => [`    let ${name}At${l} = ${base} + (${kLines ? "" : `${start} + `}${name}Line${l}) * ${valuesTotal / unit}u + (${kLines ? `${start} + ` : ""}${name}Vector${l} * 8u) / ${unit}u;`],
        "fetch": (l, k) => {
            const line = kLines ? `${k} + ${name}Line${l}` : `${start} + ${name}Line${l}`;
            const value = kLines ? `${start} + ${name}Vector${l} * 8u` : `${k} + ${name}Vector${l} * 8u`;
            const at = kLines ? `${name}At${l} + (${k}) * ${valuesTotal / unit}u` : `${name}At${l} + (${k}) / ${unit}u`;
            if (unit !== 8) {
                // Outside the matrix, no value: a count of 0.
                return { "inside": "true", "value": `vectorOf${input}(${at}, select(0u, min(${valuesTotal}u - (${value}), 8u), ${line} < ${linesTotal}u && ${value} < ${valuesTotal}u))` };
            }
            const conditions = [lineChecked && `${line} < ${linesTotal}u`, valueChecked && `${value} < ${valuesTotal}u`].filter(Boolean);
            return { "inside": conditions.join(" && ") || "true", "value": `input${input}[min(${at}, ${last}u)]` };
        }
    };
}

/**
 * Whether the kernel takes a matmul or matmulTransposed node on `device` (see the file's comment):
 * one of two operands of its result's 16-bit float, which the device holds in 16 bits (bfloat16
 * needs 16-bit integers, its storage); not a product of mixed dtypes.
 */
export function matricesTake(node, device) {
    if (node.inputs.some((input) => input.dtype !== node.output.dtype)) {
        return false;
    }
    const sizes = sizesOf(node);
    const { count, M, K, N, aT, bT } = sizes;
    // Words of 16 bits are read where an operand's rows are not aligned.
    const words = aT !== null && bT !== null && ["a", "b"].some((name) => operandOf(name, sizes).unit === 1);
    return aT !== null && bT !== null && device.target.subgroupSize === SUBGROUP && layoutOf(node.output.dtype, device.target)?.bytes === 2
        && (!words || device.target.int16) && K > 0 && M > 0 && N > 0
        && count <= MAX_WORKGROUPS && Math.ceil(M / BM) <= MAX_WORKGROUPS && Math.ceil(N / BN) <= MAX_WORKGROUPS;
}

/** Whether the sum of a product node that matricesTake() is whole, not split (partsOf()). */
export function matrixProductWhole(node) {
    const { count, M, K, N } = sizesOf(node);
    return partsOf({ count, M, K, N }) < 2;
}

/**
 * The passes of a matmul or matmulTransposed node of 16-bit floats (see the file's comment); with
 * `finish`, of one whose sum is whole, finished by element-wise work (matricesPass()).
 */
export function matrixProductPasses(node, target, finish = null) {
    const sizes = sizesOf(node);
    const { count, M, K, N } = sizes;
    const operands = [operandOf("a", sizes), operandOf("b", sizes)];
    // "cuda" loads the next tile ahead (matrix-template.js), a value at a time too since those
    // loads go out together (GPT-2's scores' gradient: 6.0 ms to 5.8).
    const pipelined = target.capability !== undefined;
    return matricesPasses(target, { "dtype": node.output.dtype, M, N, K, count, operands, "byRows": M * K < K * N, pipelined, finish });
}
