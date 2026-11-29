// "js" kernels of matrix products, a row of the result at a time: matmul's, and those of the
// composite ops dense, quantizedMatmul and matmulTransposed (see composite.js), which add up their
// products as js.matmul.rows does. Each result element gets its additions in the order and precision of the
// reference, so the results are bit for bit those of the reference kernel and decompositions.

import "../../../ops/definitions/index.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { getReferenceKernel } from "../../../ops/reference/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { compositeKernel } from "./composite.js";

// The product of a and b ({ data, shape }) into `result`, one result row at a time: for each row
// of a, the rows of b are scaled and added up into `sums`, a row of doubles of the result's
// columns, which is then stored. Memory is walked in order, which makes this several times faster
// than the reference kernel; the additions happen in the same order and precision, so the result
// is bit-for-bit the same. A batch of products (see productLayout()) is one after another.
function multiplyRows(a, b, result, wrapped, sums) {
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    const left = a.data;
    const right = b.data;
    for (let p = 0; p < count; p++) {
        const leftStart = p * rows * inner;
        const rightStart = batched ? p * inner * columns : 0;
        for (let i = 0; i < rows; i++) {
            sums.fill(0);
            for (let k = 0; k < inner; k++) {
                const scale = left[leftStart + i * inner + k];
                const offset = rightStart + k * columns;
                if (wrapped) {
                    for (let j = 0; j < columns; j++) {
                        sums[j] = (sums[j] + Math.imul(scale, right[offset + j])) | 0;
                    }
                } else {
                    for (let j = 0; j < columns; j++) {
                        sums[j] += scale * right[offset + j];
                    }
                }
            }
            result.set(sums, (p * rows + i) * columns);
        }
    }
    return result;
}

// A kernel that multiplies rows (see multiplyRows()) of the operands that `operands(inputs)` gives.
function rowsKernel(op, name, operands) {
    registerKernel({
        op,
        "backend": "js",
        name,
        "cost": () => 0.25,
        "create": (node) => {
            const wrapped = wrapsAt32Bits(node.output.dtype);
            let sums = new Float64Array(0);
            return {
                "run": (inputs, output) => {
                    const [a, b] = operands(inputs, node.attrs);
                    if (sums.length !== b.shape.at(-1)) {
                        sums = new Float64Array(b.shape.at(-1));
                    }
                    return multiplyRows(a, b, output.data, wrapped, sums);
                }
            };
        }
    });
}

rowsKernel("matmul", "js.matmul.rows", (inputs) => inputs);

// A transpose of an input of matmulTransposed, made as the reference transpose makes it.
function transposed(input, axes) {
    if (axes === null) {
        return input;
    }
    const shape = transposeAxes(axes, input.shape.length).map((axis) => input.shape[axis]);
    return { "data": getReferenceKernel("transpose")([input], { axes }, { shape, "dtype": input.dtype }), shape };
}

// matmulTransposed: its decomposition, the transposes, then the product as js.matmul.rows adds it.
rowsKernel("matmulTransposed", "js.matmulTransposed.rows", ([a, b], { axesA, axesB }) => [transposed(a, axesA), transposed(b, axesB)]);

// activation(x * kernel + bias), a row of the result at a time: the matrix product as
// js.matmul.rows adds it (in doubles, in the same order), rounded as matmul stores it, then the
// bias added and rounded as add stores it, then relu. The kernel is a matrix, so x's leading
// dimensions are all rows.
compositeKernel("dense", "js.dense.rows", ([x, kernel, bias], output, { activation }, round) => {
    const { rows, inner, columns } = productLayout(x.shape, kernel.shape);
    const sums = new Float64Array(columns);
    const result = output.data;
    const relu = activation === "relu";
    for (let i = 0; i < rows; i++) {
        sums.fill(0);
        for (let k = 0; k < inner; k++) {
            const scale = x.data[i * inner + k];
            const offset = k * columns;
            for (let j = 0; j < columns; j++) {
                sums[j] += scale * kernel.data[offset + j];
            }
        }
        for (let j = 0; j < columns; j++) {
            const value = round(round(sums[j]) + bias.data[j]);
            result[i * columns + j] = relu && value < 0 ? 0 : value;
        }
    }
    return result;
});

// quantizedMatmul, a row at a time: the codes' products added up as int32, as js.matmul.rows adds
// an int32 product (wrapping, in the same order); the sum converted to the result's dtype, times
// the row's scale, then the column's, each rounded as the decomposition's ops store it.
compositeKernel("quantizedMatmul", "js.quantizedMatmul.rows", ([a, aScale, b, bScale], output, attrs, round) => {
    const [rows, inner] = a.shape;
    const columns = b.shape[1];
    const sums = new Int32Array(columns);
    const result = output.data;
    const rowScale = (i) => aScale.data[aScale.data.length === 1 ? 0 : i];
    const columnScale = (j) => bScale.data[bScale.data.length === 1 ? 0 : j];
    for (let i = 0; i < rows; i++) {
        sums.fill(0);
        for (let k = 0; k < inner; k++) {
            const code = a.data[i * inner + k];
            const offset = k * columns;
            for (let j = 0; j < columns; j++) {
                sums[j] = (sums[j] + Math.imul(code, b.data[offset + j])) | 0;
            }
        }
        const scale = rowScale(i);
        for (let j = 0; j < columns; j++) {
            result[i * columns + j] = round(round(round(sums[j]) * scale) * columnScale(j));
        }
    }
    return result;
});
