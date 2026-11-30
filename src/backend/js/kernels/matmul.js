// "js" kernels of matrix products: matmul's, and those of the composite ops dense,
// quantizedMatmul and matmulTransposed (see composite.js). They sum blocks of 4 x 4 results in
// local variables (blocks.js), or a row at a time where the dtype wraps at 32 bits (Math.imul).
// Each result element gets its additions in the order and precision of the reference, so the
// results are bit for bit those of the reference kernel and decompositions.

import "../../../ops/definitions/index.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { getReferenceKernel } from "../../../ops/reference/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { multiplyBlocks } from "./blocks.js";
import { compositeKernel } from "./composite.js";

// The product of a and b ({ data, shape }) into `result`, one result row at a time, for dtypes
// that wrap at 32 bits: for each row of a, the rows of b are scaled and added up, wrapping as they
// go, into a row of sums of the result's columns, which is then stored. A batch of products (see
// productLayout()) is one after another.
function multiplyRows(a, b, result) {
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    const left = a.data;
    const right = b.data;
    const sums = new Float64Array(columns);
    for (let p = 0; p < count; p++) {
        const leftStart = p * rows * inner;
        const rightStart = batched ? p * inner * columns : 0;
        for (let i = 0; i < rows; i++) {
            sums.fill(0);
            for (let k = 0; k < inner; k++) {
                const scale = left[leftStart + i * inner + k];
                const offset = rightStart + k * columns;
                for (let j = 0; j < columns; j++) {
                    sums[j] = (sums[j] + Math.imul(scale, right[offset + j])) | 0;
                }
            }
            result.set(sums, (p * rows + i) * columns);
        }
    }
    return result;
}

// The product of a and b ({ data, shape }) into `result`: in blocks, a batch of products (see
// productLayout()) one after another; a row at a time where the dtype wraps at 32 bits.
function multiply(a, b, result, wrapped) {
    if (wrapped) {
        return multiplyRows(a, b, result);
    }
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    for (let p = 0; p < count; p++) {
        multiplyBlocks(a.data, p * rows * inner, inner, 1, b.data, batched ? p * inner * columns : 0, columns, 1, result, p * rows * columns, rows, inner, columns);
    }
    return result;
}

// A kernel of a product: run(inputs, attrs, result, wrapped) multiplies into result.
function productKernel(op, name, run) {
    registerKernel({
        op,
        "backend": "js",
        name,
        "cost": () => 0.25,
        "create": (node) => {
            const wrapped = wrapsAt32Bits(node.output.dtype);
            return { "run": (inputs, output) => run(inputs, node.attrs, output.data, wrapped) };
        }
    });
}

productKernel("matmul", "js.matmul.rows", ([a, b], attrs, result, wrapped) => multiply(a, b, result, wrapped));

// A transpose of an input of matmulTransposed, made as the reference transpose makes it.
function transposed(input, axes) {
    if (axes === null) {
        return input;
    }
    const shape = transposeAxes(axes, input.shape.length).map((axis) => input.shape[axis]);
    return { "data": getReferenceKernel("transpose")([input], { axes }, { shape, "dtype": input.dtype }), shape };
}

// An operand of matmulTransposed as the product reads it: a matrix whose two axes swap is read
// where it is ({ swapped: true }); any other transpose is made first.
function operand(input, axes) {
    if (axes !== null && input.shape.length === 2 && axes[0] === 1 && axes[1] === 0) {
        return { "data": input.data, "shape": [input.shape[1], input.shape[0]], "swapped": true };
    }
    return { ...transposed(input, axes), "swapped": false };
}

// matmulTransposed: its decomposition, the transposes, then the product, with the transposes of
// matrices read where they are, without copies. A batch of products, or a dtype that wraps at 32
// bits, has its transposes made first.
productKernel("matmulTransposed", "js.matmulTransposed.rows", ([a, b], { axesA, axesB }, result, wrapped) => {
    const left = operand(a, axesA);
    const right = operand(b, axesB);
    if (wrapped || right.shape.length !== 2) {
        return multiply(transposed(a, axesA), transposed(b, axesB), result, wrapped);
    }
    const { rows, inner, columns } = productLayout(left.shape, right.shape);
    const [ais, aks] = left.swapped ? [1, rows] : [inner, 1];
    const [bks, bjs] = right.swapped ? [1, inner] : [columns, 1];
    return multiplyBlocks(left.data, 0, ais, aks, right.data, 0, bks, bjs, result, 0, rows, inner, columns);
});

// activation(x * kernel + bias): the matrix product in blocks, each element rounded as matmul
// stores it, then the bias added and rounded as add stores it, then relu. The kernel is a
// matrix, so x's leading dimensions are all rows.
compositeKernel("dense", "js.dense.rows", ([x, kernel, bias], output, { activation }, round) => {
    const { rows, inner, columns } = productLayout(x.shape, kernel.shape);
    const epilogue = { "bias": bias.data, round, "relu": activation === "relu" };
    return multiplyBlocks(x.data, 0, inner, 1, kernel.data, 0, columns, 1, output.data, 0, rows, inner, columns, epilogue);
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
