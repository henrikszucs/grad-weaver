// "wasm" kernels of the matrix products: matmul, matmulTransposed and dense, in WebAssembly SIMD
// (product-text.js), for float32 and float64. Their results are bit for bit those of the "js"
// kernels and the reference. Every transpose of matmulTransposed is read where it is: a matrix
// whose two axes swap by its strides alone, and any other (a batch of products with transposes,
// as attention's decomposition has them) as products that each start at an address of their own
// in a and b (transposed-products.js). Other dtypes run on the "js" kernels, which "wasm" inherits.
//
// Every operand is in the device's memory (core/runtime/executable/host-memory.js copies in what
// is not), so a kernel passes the byte addresses of its operands to the module's functions. A
// product is a job (backend/cpu/threads/jobs.js) whose units are the rows of its products, which
// the device's threads share where it has several: each computes whole rows, on its own instance
// of the module over the shared memory (../threads.js). A product of fewer rows than threads have
// work for (a prediction of one sample) is a job whose units are runs of columns of its rows
// instead (columnChunks() of cpu/products.js): each result element is still summed by one call,
// in the same order, so the results are the same for any number of threads.

import "../../../ops/definitions/index.js";
import { productLayout, sumsInFloat32, swapsMatrix } from "../../../ops/definitions/linalg.js";
import { columnChunks } from "../../cpu/products.js";
import { defineJob } from "../../cpu/threads/jobs.js";
import { runJob } from "../../cpu/threads/run.js";
import { exportsOf } from "../threads.js";
import { COLUMNS, rangesOf } from "./block-text.js";
import { productModuleText, SINGLE_COLUMNS } from "./product-text.js";
import { moduleKey, registerWasmKernel, sameDType, SIZES, sumsAsHeld } from "./register.js";
import { leadOffset, transposedReading } from "./transposed-products.js";

// True if a matmulTransposed's operands are each as they are or a matrix whose two axes swap, with
// b a matrix: one product, whose rows follow one another. (Its other forms: transposed-products.js.)
function swapsMatrices({ attrs, inputs }) {
    const [a, b] = inputs.map((input) => input.shape);
    return (attrs.axesA === null || swapsMatrix(attrs.axesA, a)) && (attrs.axesB === null || swapsMatrix(attrs.axesB, b)) && b.length === 2;
}

/**
 * How a node's product reads its operands, for concrete shapes: { count, rows, inner, columns }
 * (see productLayout()) and the strides in elements: a[i][k] at i * ais + k * aks, b[k][j] at
 * k * bks + j * bjs, and between the products of a batch, aStep and bStep; or, where the products
 * of a batch do not follow one another at one step, `lead`, which says where each starts.
 */
function readingOf(node) {
    const [a, b] = node.inputs.map((input) => input.shape);
    if (node.op !== "matmulTransposed") {
        const { count, rows, inner, columns, batched } = productLayout(a, b);
        return { count, rows, inner, columns, "ais": inner, "aks": 1, "bks": columns, "bjs": 1, "aStep": rows * inner, "bStep": batched ? inner * columns : 0 };
    }
    const { axesA, axesB } = node.attrs;
    if (!swapsMatrices(node)) {
        return transposedReading(a, axesA, b, axesB);
    }
    const left = axesA === null ? a : [a[1], a[0]];
    const right = axesB === null ? b : [b[1], b[0]];
    const { rows, inner, columns } = productLayout(left, right);
    return {
        "count": 1, rows, inner, columns,
        "ais": axesA === null ? inner : 1, "aks": axesA === null ? 1 : rows,
        "bks": axesB === null ? columns : 1, "bjs": axesB === null ? 1 : inner,
        "aStep": 0, "bStep": 0
    };
}

// True if the kernels take a node: float32 or float64 throughout, in any form. Asked also while
// a step is compiled, when the batch dimension is not known yet.
const supports = (node) => sameDType(node) && sumsAsHeld(node);

// Rows [first, last) of `count` products from product p, the first of them at a, b and c: blocks
// of 4 rows, then the rows left over, each in blocks of 8, 2 and 1 columns. A block never spans
// two products, whose rows are not next to each other in a or c. (With job.lead, `count` is 1.)
function multiplyRows(exports, job, p, count, first, last, columnRanges = job.columnRanges) {
    const fours = first + Math.floor((last - first) / 4) * 4;
    const a = job.a + (job.lead === null ? p * job.aStep : leadOffset(job.lead.sizes, job.lead.a, p));
    const b = job.b + (job.lead === null ? p * job.bStep : leadOffset(job.lead.sizes, job.lead.b, p));
    const c = job.c + p * job.cStep;
    for (const [R, rowStart, rowEnd] of [[4, first, fours], [1, fours, last]]) {
        if (rowStart < rowEnd) {
            for (const [C, colStart, colEnd] of columnRanges) {
                exports[`block${R}x${C}`](a, job.ais, job.aks, b, job.bks, job.bjs, c, job.cs, job.bias, job.inner, rowStart, rowEnd, colStart, colEnd, count, job.aStep, job.bStep, job.cStep);
            }
        }
    }
}

/**
 * One product with a thread's functions of the products' module (`exports`, see productModuleText()
 * for the variant: b's columns next to each other, no epilogue): c[i][j] = sum over k < inner of
 * a[i][k] * b[k][j], for i < rows and j < columns, at byte addresses and strides as a job's (bjs,
 * b's column stride, is the element size). For kernels made of products (attention). Only the
 * rows [first, last) are computed.
 */
export function multiply(exports, { a, ais, aks, b, bks, bjs, c, cs }, rows, inner, columns, first = 0, last = rows) {
    const job = { a, ais, aks, b, bks, bjs, c, cs, "bias": 0, inner, "aStep": 0, "bStep": 0, "cStep": 0, "lead": null, "columnRanges": rangesOf(columns, COLUMNS) };
    multiplyRows(exports, job, 0, 1, first, last);
}

/**
 * A product job: { key, a, b, c, bias, ais, aks, bks, bjs, cs, aStep, bStep, cStep, lead, inner,
 * count, rows, columnRanges }, byte addresses and strides of the products of readingOf(), and the
 * key of the module's instances. Its units are the rows of all its products, product after
 * product; a range of them is computed as whole products where it holds some (one at a time
 * where `lead` says where each starts), the others row by row.
 */
defineJob("wasm.product", {
    "grain": 4,
    "units": (job) => job.count * job.rows,
    "work": (job) => job.count * job.rows * job.inner * job.columns,
    "run": (job, start, end) => {
        const exports = exportsOf(job.key);
        for (let unit = start; unit < end;) {
            const p = Math.floor(unit / job.rows);
            const first = unit - p * job.rows;
            const wholes = first === 0 ? Math.floor((end - unit) / job.rows) : 0;
            const whole = job.lead === null ? wholes : Math.min(wholes, 1);
            if (whole > 0) {
                multiplyRows(exports, job, p, whole, 0, job.rows);
                unit += whole * job.rows;
            } else {
                const last = Math.min(job.rows, first + end - unit);
                multiplyRows(exports, job, p, 1, first, last);
                unit += last - first;
            }
        }
    }
});

// A product job split by columns (see the top): its units are runs of `width` columns (a multiple
// of 8) of each row of its products, `chunks` to a row.
defineJob("wasm.productColumns", {
    "units": (job) => job.count * job.rows * job.chunks,
    "work": (job) => job.count * job.rows * job.inner * job.columns,
    "run": (job, start, end) => {
        const exports = exportsOf(job.key);
        for (let unit = start; unit < end; unit++) {
            const row = Math.floor(unit / job.chunks);
            const p = Math.floor(row / job.rows);
            const first = job.width * (unit - row * job.chunks);
            const ranges = rangesOf(Math.min(job.width, job.columns - first), job.widths).map(([size, from, to]) => [size, from + first, to + first]);
            multiplyRows(exports, job, p, 1, row - p * job.rows, row - p * job.rows + 1, ranges);
        }
    }
});

// The kernel of a node: run(inputs, output) computes the product into output.data, as a job.
// (dequantized.js makes a dense or matmul node's of its own.)
export function create(node, device) {
    const { dtype } = node.output;
    const size = SIZES[dtype];
    const reading = readingOf(node);
    const { count, rows, inner, columns } = reading;
    const epilogue = node.op !== "dense" ? null : (node.attrs.activation === "relu" ? "relu" : "bias");
    const single = sumsInFloat32(node.attrs, dtype);
    const key = moduleKey(device, productModuleText, { dtype, "contiguous": reading.bjs === 1, epilogue, single });
    const [ais, aks, bks, bjs] = [reading.ais, reading.aks, reading.bks, reading.bjs].map((stride) => stride * size);
    const [aStep, bStep, cs, cStep] = [reading.aStep, reading.bStep, columns, rows * columns].map((stride) => stride * size);
    const inBytes = (strides) => strides.map((stride) => stride * size);
    const lead = reading.lead ? { "sizes": reading.lead.sizes, "a": inBytes(reading.lead.a), "b": inBytes(reading.lead.b) } : null;
    const split = columnChunks(count * rows, columns, device.threads);
    const job = {
        key, "a": 0, "b": 0, "c": 0, "bias": 0, ais, aks, bks, bjs, cs, aStep, bStep, cStep, lead,
        inner, count, rows, columns, "columnRanges": rangesOf(columns, single ? SINGLE_COLUMNS : COLUMNS), "widths": single ? SINGLE_COLUMNS : COLUMNS, ...split
    };
    const kind = split.chunks > 1 ? "wasm.productColumns" : "wasm.product";
    return {
        "run": (inputs, output) => {
            const [a, b, bias] = inputs.map((input) => input.data);
            job.key = device.keyFor(key, output.data);
            job.a = a.byteOffset;
            job.b = b.byteOffset;
            job.c = output.data.byteOffset;
            job.bias = bias === undefined ? 0 : bias.byteOffset;
            return runJob(device, kind, job, output.data);
        }
    };
}

for (const op of ["matmul", "matmulTransposed", "dense"]) {
    registerWasmKernel(op, "simd", { supports, create });
}
