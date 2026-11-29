// The matrix product shaders: a tiled product (tiled.js), and one whose sums are split into chunks
// (split-product.js) for few products with long sums. Both also compute dense (with stored() of
// stored.js), quantizedMatmul, and matmulTransposed, whose operands they read through the
// transposes, without copies.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { offsetExpression, Shader } from "../wgsl/index.js";
import { splitProduct, splitting } from "./split-product.js";
import { stored } from "./stored.js";
import { tiledProduct } from "./tiled.js";

// The split product's chunks each add up at least this many terms. Splitting pays for sums of
// at least LONG_SUM terms in products of at least SPLIT_WORK multiplications: below those, the
// second pass costs about what the chunks gain (tests/bench/kernels.mjs).
const SHORTEST_CHUNK = 64;
const LONG_SUM = 512;
const SPLIT_WORK = 2 ** 21;

// quantizedMatmul's result from the int32 sum of the codes: converted to the result's dtype
// (exactly as the host rounds), times the scale of its row, then of its column. A scale of one
// element is the same for all.
function rescaled(shader, node, sum, row, column) {
    const { dtype } = node.output;
    const [, aScale, , bScale] = node.inputs;
    const type = shader.computeOf(dtype);
    const at = (scale, index) => (scale.shape.reduce((count, size) => count * size, 1) === 1 ? "0u" : index);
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

// The matrices of a matmul, dense, quantizedMatmul or matmulTransposed node (quantizedMatmul takes
// [a, aScale, b, bScale]), as the product reads them, and its sizes: `products` products of
// [M, K] and [K, N] (see productLayout()).
function sizesOf(node) {
    const quantized = node.op === "quantizedMatmul";
    const [a, b] = quantized ? [node.inputs[0], node.inputs[2]] : node.inputs;
    const [readA, readB] = [operandOf(a, node.attrs.axesA), operandOf(b, node.attrs.axesB)];
    const { count, rows, inner, columns, batched } = productLayout(readA.shape, readB.shape);
    return { quantized, a, b, readA, readB, batched, "M": rows, "N": columns, "K": inner, "products": count };
}

// The lines that load element `flat` of an operand (in the order of the shape it is read in) from
// `array`, in the type of the product, and whether consecutive elements of its last dimension
// are next to each other in memory.
function loadOf(shader, array, input, read, flat, plain, type) {
    const at = read.steps === null ? plain : offsetExpression(`(${flat})`, read.shape, read.steps);
    return {
        "lines": [`let value = ${shader.load(`${array}[${at}]`, input.dtype)};`, `return ${shader.widen("value", input.dtype, type)};`],
        "contiguous": read.steps === null || read.steps.at(-1) === 1
    };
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
    const loadA = loadOf(shader, "input0", a, readA, `(p * ${rows}u + m) * ${inner}u + k`, `p * ${rows * inner}u + m * ${inner}u + k`, type);
    const flatB = batched ? `(p * ${inner}u + k) * ${columns}u + n` : `k * ${columns}u + n`;
    const loadB = loadOf(shader, bInput, b, readB, flatB, flatB, type);
    return {
        "product": {
            "M": rows,
            "N": columns,
            "K": inner,
            type,
            "loadA": loadA.lines,
            "aAlongK": loadA.contiguous,
            "loadB": loadB.lines,
            "bAlongN": loadB.contiguous,
            products
        },
        "store": [`output0[p * ${rows * columns}u + m * ${columns}u + n] = ${quantized ? rescaled(shader, node, "sum", "m", "n") : stored(shader, node, "sum", "n")};`]
    };
}

// The split of a product node's sums for a device (see splitting()): as many workgroups as a
// product in one pass aims at.
function splitOf(node, target) {
    const { M, N, K, products } = sizesOf(node);
    return splitting(M, N, K, products, { "workgroups": target.parallelWorkgroups, "shortest": SHORTEST_CHUNK });
}

// True if splitting the sums of a product node pays: long sums, in more than one chunk.
export function productSplitPays(node, target) {
    const { M, N, K, products } = sizesOf(node);
    return K >= LONG_SUM && M * N * K * products >= SPLIT_WORK && splitOf(node, target).chunks > 1;
}

// matmul, dense and quantizedMatmul as a tiled product: each workgroup computes a tile of the
// result, each invocation a block of it, from tiles of both matrices in workgroup memory.
export function matmulShader(node, target) {
    const shader = new Shader(target);
    const { product, store } = productOf(shader, node);
    const { lines, workgroups } = tiledProduct({ ...product, store, "maxWorkgroups": shader.maxWorkgroups, "parallelWorkgroups": shader.parallelWorkgroups });
    const source = shader.source([...shader.buffers(node.inputs.map((input) => input.dtype), [node.output.dtype]), "", ...lines]);
    return { source, workgroups, "count": product.products * product.M * product.N };
}

// matmul, dense and quantizedMatmul as a split product: { passes, scratch }.
export function matmulSplitShader(node, target) {
    const shader = new Shader(target);
    const { product, store } = productOf(shader, node);
    return splitProduct(shader, node.inputs.map((input) => input.dtype), node.output.dtype, { ...product, ...splitOf(node, target) }, store);
}
