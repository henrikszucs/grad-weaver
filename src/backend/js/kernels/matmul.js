// "js" kernels of matrix products, a row of the result at a time: matmul's, and those of the
// composite ops dense and quantizedMatmul (see composite.js), which add up their products as
// js.matmul.rows does. Each result element gets its additions in the order and precision of the
// reference, so the results are bit for bit those of the reference kernel and decompositions.

import "../../../ops/definitions/index.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { compositeKernel } from "./composite.js";

/**
 * Matrix product, one result row at a time. For each row of `a`, the rows of `b` are scaled and
 * added up into a row of doubles, which is then stored. Memory is walked in order, which makes
 * this several times faster than the reference kernel. The additions happen in the same order
 * and precision as in the reference, so the result is bit-for-bit the same. A batch of products
 * (see productLayout()) is one product after another.
 */
registerKernel({
    "op": "matmul",
    "backend": "js",
    "name": "js.matmul.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        let sums = new Float64Array(0);
        return {
            "run": ([a, b], output) => {
                const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
                if (sums.length !== columns) {
                    sums = new Float64Array(columns);
                }
                const left = a.data;
                const right = b.data;
                const result = output.data;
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
        };
    }
});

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
