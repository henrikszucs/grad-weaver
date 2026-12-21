// The matrix product shaders: a tiled product (tiled.js), one whose sums are split into chunks
// (split-product.js) for few products with long sums, and one for products of few rows
// (rows-product.js). Both also compute dense (with stored() of
// stored.js), quantizedMatmul, and matmulTransposed, whose operands they read through the
// transposes, without copies.

import { sizeOf } from "../../../core/graph/shape.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { offsetExpression } from "../wgsl/index.js";
import { productShaders } from "./products.js";
import { stored } from "./stored.js";

// quantizedMatmul's result from the int32 sum of the codes: converted to the result's dtype
// (exactly as the host rounds), times the scale of its row, then of its column. A scale of one
// element is the same for all.
function rescaled(shader, node, sum, row, column) {
    const { dtype } = node.output;
    const [, aScale, , bScale] = node.inputs;
    const type = shader.computeOf(dtype);
    const at = (scale, index) => (sizeOf(scale.shape) === 1 ? "0u" : index);
    let value = shader.round(shader.widen(sum, "int32", type), dtype);
    value = shader.round(`${value} * ${shader.load(`input1[${at(aScale, row)}]`, aScale.dtype)}`, dtype);
    value = shader.round(`${value} * ${shader.load(`input3[${at(bScale, column)}]`, bScale.dtype)}`, dtype);
    return shader.store(value, dtype);
}

// An operand as the product reads it: its shape, and for a transpose of an input (matmulTransposed)
// the steps in the input that each of its dimensions moves (see offsetExpression()).
function operandOf(input, axes) {
    if (axes === undefined || axes === null) {
        return { "shape": input.shape, "steps": null };
    }
    const order = transposeAxes(axes, input.shape.length);
    const strides = stridesOf(input.shape);
    return { "shape": order.map((axis) => input.shape[axis]), "steps": order.map((axis) => strides[axis]) };
}

// The matrices of a matmul, dense, quantizedMatmul, matmulTransposed, dequantizedMatmul or
// dequantizedDense node (quantizedMatmul takes [a, aScale, b, bScale], the dequantized products b
// as codes and a scale), as the product reads them, and its sizes: `products` products of [M, K]
// and [K, N] (see productLayout()).
function sizesOf(node) {
    const quantized = node.op === "quantizedMatmul";
    const [a, b] = quantized ? [node.inputs[0], node.inputs[2]] : node.inputs;
    const [readA, readB] = [operandOf(a, node.attrs.axesA), operandOf(b, node.attrs.axesB)];
    const { count, rows, inner, columns, batched } = productLayout(readA.shape, readB.shape);
    return { quantized, a, b, readA, readB, batched, "M": rows, "N": columns, "K": inner, "products": count };
}

// The lines that load an element of an operand from `array`, in the type of the product, and
// whether consecutive elements of its last dimension are next to each other in memory. The element
// is `plain` where the operand is read as it is, else row `row` of the shape it is read in, all
// dimensions but the last, at `last` along the last: from those, not from its index in the shape,
// which would be divided by the last dimension again, a size that may be a parameter
// (kernels/batch-sizes.js).
function loadOf(shader, array, input, read, { row, last, plain }, type, bits = null) {
    const lastStep = read.shape.at(-1) === 1 ? 0 : read.steps?.at(-1);
    const terms = read.steps === null ? [] : [
        offsetExpression(`(${row})`, read.shape.slice(0, -1), read.steps.slice(0, -1)),
        ...(lastStep === 0 ? [] : [lastStep === 1 ? last : `${last} * ${lastStep}u`])
    ].filter((term) => term !== "0u");
    const at = read.steps === null ? plain : (terms.join(" + ") || "0u");
    const value = bits === null ? shader.load(`${array}[${at}]`, input.dtype) : shader.unpacked(array, at, bits, input.dtype);
    return {
        "lines": [`let value = ${value};`, `return ${shader.widen("value", input.dtype, type)};`],
        "contiguous": read.steps === null || read.steps.at(-1) === 1
    };
}

// The products of a quantized weight, whose b is a matrix of codes, and a scale (input 2) that
// broadcasts to it.
const DEQUANTIZED = new Set(["dequantizedMatmul", "dequantizedDense"]);

// The lines that load element (k, n) of a dequantized product's weight: its code, as the product's
// type, times its scale, rounded as dequantize's decomposition rounds it.
function scaledLoad(shader, node, codeLines) {
    const scale = node.inputs[2];
    const { dtype } = node.output;
    const [rows, columns] = [1, 1, ...scale.shape].slice(-2);
    const at = [rows === 1 ? null : `k * ${columns}u`, columns === 1 ? null : "n"].filter((term) => term !== null).join(" + ") || "0u";
    return [
        ...codeLines.slice(0, -1),
        `let code = ${codeLines.at(-1).slice("return ".length, -1)};`,
        `return ${shader.round(`${shader.round("code", dtype)} * ${shader.load(`input2[${at}]`, scale.dtype)}`, dtype)};`
    ];
}

/**
 * The product of a matmul, dense or quantizedMatmul node: { product, store }, the options of
 * tiledProduct() and the lines that store `sum`, element (m, n) of product p. Floats are summed
 * in float32 (the host sums in doubles); integers wrap exactly as on the host; quantizedMatmul
 * sums its codes in int32.
 */
function productOf(shader, node) {
    const { quantized, a, b, readA, readB, batched, M: rows, N: columns, K: inner, products } = sizesOf(node);
    const bInput = quantized ? "input2" : "input1";
    const type = quantized ? "i32" : shader.computeOf(node.output.dtype);
    // Element (m, k) of product p is element (p * M + m) * K + k of a as it is read; b's matrix
    // is one for all products unless the product is batched.
    const loadA = loadOf(shader, "input0", a, readA, { "row": `p * ${rows}u + m`, "last": "k", "plain": `p * ${rows * inner}u + m * ${inner}u + k` }, type);
    const rowB = batched ? `p * ${inner}u + k` : "k";
    const loadB = loadOf(shader, bInput, b, readB, { "row": rowB, "last": "n", "plain": `(${rowB}) * ${columns}u + n` }, type, node.packed?.get(1) ?? null);
    return {
        "product": {
            "M": rows,
            "N": columns,
            "K": inner,
            type,
            "loadA": loadA.lines,
            "aAlongK": loadA.contiguous,
            "loadB": DEQUANTIZED.has(node.op) ? scaledLoad(shader, node, loadB.lines) : loadB.lines,
            "bAlongN": loadB.contiguous,
            products
        },
        "store": [`output0[p * ${rows * columns}u + m * ${columns}u + n] = ${quantized ? rescaled(shader, node, "sum", "m", "n") : stored(shader, node, "sum", "n")};`]
    };
}

// matmul, dense, quantizedMatmul and matmulTransposed as a tiled product, in one pass or split
// (products.js).
// Its split passes take blocks of 8 x 4 where the device's tiles hold them (splitting()).
const shaders = productShaders(productOf, sizesOf, { "largeSplits": true });
export const matmulShader = shaders.tiled;
export const matmulSplitPasses = shaders.split;
export const matmulSplitPays = shaders.splitPays;
export const matmulRowsShader = shaders.rows;
export const matmulFewRows = shaders.fewRows;
