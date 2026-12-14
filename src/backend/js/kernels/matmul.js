// "js" kernels of matrix products: matmul's, and those of the composite ops dense,
// quantizedMatmul and matmulTransposed (see composite.js). They sum blocks of 4 x 4 results in
// local variables (blocks.js), on the device's threads where it has several (cpu/threads/), or a row
// at a time where the dtype wraps at 32 bits (Math.imul).
// Each result element gets its additions in the order and precision of the reference, so the
// results are bit for bit those of the reference kernel and decompositions. A product of fewer rows
// than the threads have work for is split by runs of columns instead (cpu/products.js).

import "../../../ops/definitions/index.js";
import { productLayout, swapsMatrix } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { getReferenceKernel } from "../../../ops/reference/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { generalDTypes } from "./dtypes.js";
import { columnChunks } from "../../cpu/products.js";
import { defineJob } from "../../cpu/threads/jobs.js";
import { runJob } from "../../cpu/threads/run.js";
import { epilogueFor, epilogueOf, multiplyBlocks, multiplySingle } from "./blocks.js";
import { compositeKernel } from "./composite.js";

// The work of the products that the device's threads share: `count` products of rows x inner
// times inner x columns (see multiplyBlocks()); product p starts at aStart + p * aStep,
// bStart + p * bStep and start + p * resultStep. A unit is a row, in blocks of 4.
defineJob("product", {
    "grain": 4,
    "units": (job) => job.count * job.rows,
    "work": (job) => job.count * job.rows * job.inner * job.columns,
    "run": (job, start, end) => {
        const epilogue = epilogueOf(job);
        const multiply = job.single ? multiplySingle : multiplyBlocks;
        for (let unit = start; unit < end;) {
            const p = Math.floor(unit / job.rows);
            const rowStart = unit - p * job.rows;
            const rowEnd = Math.min(job.rows, rowStart + end - unit);
            multiply(job.a, job.aStart + p * job.aStep, job.ais, job.aks, job.b, job.bStart + p * job.bStep, job.bks, job.bjs,
                job.result, job.start + p * job.resultStep, job.rows, job.inner, job.columns, epilogue, rowStart, rowEnd);
            unit += rowEnd - rowStart;
        }
    }
});

// The product job split by columns (cpu/products.js): its units are runs of `width` columns of each
// row of its products, `chunks` to a row; dense's bias is read from the run's first column.
defineJob("productColumns", {
    "units": (job) => job.count * job.rows * job.chunks,
    "work": (job) => job.count * job.rows * job.inner * job.columns,
    "run": (job, start, end) => {
        const epilogue = epilogueOf(job);
        const multiply = job.single ? multiplySingle : multiplyBlocks;
        for (let unit = start; unit < end; unit++) {
            const row = Math.floor(unit / job.chunks);
            const p = Math.floor(row / job.rows);
            const i = row - p * job.rows;
            const first = job.width * (unit - row * job.chunks);
            const from = epilogue === null ? null : { ...epilogue, "bias": epilogue.bias.subarray(first) };
            multiply(job.a, job.aStart + p * job.aStep, job.ais, job.aks, job.b, job.bStart + p * job.bStep + first * job.bjs, job.bks, job.bjs,
                job.result, job.start + p * job.resultStep + first, job.rows, job.inner, Math.min(job.width, job.columns - first), from, i, i + 1, job.columns);
        }
    }
});

// Runs a product job on the device's threads: by rows, or by runs of columns where it has few rows.
function runProduct(device, job, output) {
    const split = columnChunks(job.count * job.rows, job.columns, device?.threads ?? 1);
    return split.chunks > 1 ? runJob(device, "productColumns", { ...job, ...split }, output) : runJob(device, "product", job, output);
}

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

// A product job (cpu/threads/jobs.js) of one product, or of a batch of them: a[i, k] at aStart + i *
// ais + k * aks, b[k, j] at k * bks + j * bjs, the result row by row; `single` sums in float32.
function productJob(a, ais, aks, b, bks, bjs, result, { count = 1, rows, inner, columns, batched = false }, epilogue = null, single = false) {
    return {
        a, "aStart": 0, "aStep": rows * inner, ais, aks,
        b, "bStart": 0, "bStep": batched ? inner * columns : 0, bks, bjs,
        result, "start": 0, "resultStep": rows * columns,
        count, rows, inner, columns, epilogue, single
    };
}

// True if a node's product sums in float32: its `accumulate` says so, and its dtype is a float
// other than float64 (ops/definitions/linalg.js ACCUMULATE).
const sumsSingle = (attrs, dtype) => attrs.accumulate === "float32" && dtype !== "float64";

// The product of a and b ({ data, shape }) into `result`: in blocks (see productLayout() for a
// batch of products), on the device's threads where it has several; a row at a time where the
// dtype wraps at 32 bits.
function multiply(a, b, result, wrapped, device, single = false) {
    if (wrapped) {
        return multiplyRows(a, b, result);
    }
    const layout = productLayout(a.shape, b.shape);
    return runProduct(device, productJob(a.data, layout.inner, 1, b.data, layout.columns, 1, result, layout, null, single), result);
}

// A kernel of a product: run(inputs, attrs, result, wrapped, device) multiplies into result.
function productKernel(op, name, run) {
    registerKernel({
        op,
        "backend": "js",
        name,
        "dtypes": generalDTypes,
        "cost": () => 0.25,
        "create": (node, device) => {
            const wrapped = wrapsAt32Bits(node.output.dtype);
            const single = sumsSingle(node.attrs, node.output.dtype);
            return { "run": (inputs, output) => run(inputs, node.attrs, output.data, wrapped, device, single) };
        }
    });
}

productKernel("matmul", "js.matmul.rows", ([a, b], attrs, result, wrapped, device, single) => multiply(a, b, result, wrapped, device, single));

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
    if (swapsMatrix(axes, input.shape)) {
        return { "data": input.data, "shape": [input.shape[1], input.shape[0]], "swapped": true };
    }
    return { ...transposed(input, axes), "swapped": false };
}

// matmulTransposed: its decomposition, the transposes, then the product, with the transposes of
// matrices read where they are, without copies. A batch of products, or a dtype that wraps at 32
// bits, has its transposes made first, each once.
productKernel("matmulTransposed", "js.matmulTransposed.rows", ([a, b], { axesA, axesB }, result, wrapped, device, single) => {
    if (wrapped || b.shape.length !== 2) {
        return multiply(transposed(a, axesA), transposed(b, axesB), result, wrapped, device, single);
    }
    const left = operand(a, axesA);
    const right = operand(b, axesB);
    const layout = productLayout(left.shape, right.shape);
    const [ais, aks] = left.swapped ? [1, layout.rows] : [layout.inner, 1];
    const [bks, bjs] = right.swapped ? [1, layout.inner] : [layout.columns, 1];
    return runProduct(device, productJob(left.data, ais, aks, right.data, bks, bjs, result, layout, null, single), result);
});

// activation(x * kernel + bias): the matrix product in blocks, each element rounded as matmul
// stores it, then the bias added and rounded as add stores it, then relu. The kernel is a
// matrix, so x's leading dimensions are all rows.
export function denseInto(x, kernel, bias, output, attrs, device) {
    const layout = productLayout(x.shape, kernel.shape);
    const epilogue = epilogueFor(bias, output, attrs.activation);
    return runProduct(device, productJob(x.data, layout.inner, 1, kernel.data, layout.columns, 1, output.data, layout, epilogue, sumsSingle(attrs, output.dtype)), output.data);
}
compositeKernel("dense", "js.dense.rows", ([x, kernel, bias], output, attrs, round, device) => denseInto(x, kernel, bias, output, attrs, device));

// matmul of floats into `output` (dequantized.js).
export const matmulInto = (a, b, output, attrs, device) => multiply(a, b, output.data, false, device, sumsSingle(attrs, output.dtype));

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
