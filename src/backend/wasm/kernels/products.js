// "wasm" kernels of the matrix products: matmul, matmulTransposed and dense, in WebAssembly SIMD
// (product-text.js), for float32 and float64. Their results are bit for bit those of the "js"
// kernels and the reference. Other dtypes, and the forms these kernels do not read in place (a
// transpose other than a matrix's two axes swapped, a batch of products with transposes), run on
// the "js" kernels, which "wasm" inherits.
//
// Every operand is in the device's memory (core/runtime/executable/host-memory.js copies in what
// is not), so a kernel passes the byte addresses of its operands to the module's functions.

import "../../../ops/definitions/index.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { THREAD_WORK } from "../../js/threads/run.js";
import { registerKernel } from "../../kernels.js";
import { compileModule } from "../assembler/index.js";
import { BLOCKS, productModuleText } from "./product-text.js";

const DTYPES = ["float32", "float64"];
const SIZES = { "float32": 4, "float64": 8 };

// The module's functions for a variant, on a device (see productModuleText()).
function functionsOf(device, dtype, contiguous, epilogue) {
    const exports = device.instantiate(compileModule(productModuleText({ dtype, contiguous, epilogue, "shared": device.shared })));
    return Object.fromEntries(BLOCKS.map(([R, C]) => [`${R}x${C}`, exports[`block${R}x${C}`]]));
}

// True if these kernels read a matmulTransposed's operands where they are: each one as it is, or a
// matrix whose two axes swap, with b a matrix. (Its other forms make their transposes first.)
function inPlace({ op, attrs, inputs }) {
    if (op !== "matmulTransposed") {
        return true;
    }
    const [a, b] = inputs.map((input) => input.shape);
    const swapped = (axes, shape) => axes !== null && shape.length === 2 && axes[0] === 1 && axes[1] === 0;
    return (attrs.axesA === null || swapped(attrs.axesA, a)) && (attrs.axesB === null || swapped(attrs.axesB, b)) && b.length === 2;
}

/**
 * How a node's product reads its operands, for concrete shapes: { count, rows, inner, columns }
 * (see productLayout()) and the strides in elements: a[i][k] at i * ais + k * aks, b[k][j] at
 * k * bks + j * bjs, and between the products of a batch, aStep and bStep.
 */
function readingOf(node) {
    const [a, b] = node.inputs.map((input) => input.shape);
    if (node.op !== "matmulTransposed") {
        const { count, rows, inner, columns, batched } = productLayout(a, b);
        return { count, rows, inner, columns, "ais": inner, "aks": 1, "bks": columns, "bjs": 1, "aStep": rows * inner, "bStep": batched ? inner * columns : 0 };
    }
    const { axesA, axesB } = node.attrs;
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

// True if the kernels take a node: float32 or float64 throughout, read in place. Asked also while
// a step is compiled, when the batch dimension is not known yet, so it looks only at the form.
function supports(node) {
    const { dtype } = node.output;
    return DTYPES.includes(dtype) && node.inputs.every((input) => input.dtype === dtype) && inPlace(node);
}

// Cheaper than the "js" kernels (0.25), except where those share the work of a large product
// with the device's threads, which these kernels do not do yet.
function cost(node, device) {
    const { count, rows, inner, columns } = readingOf(node);
    return device.threads > 1 && count * rows * inner * columns >= THREAD_WORK ? 0.3 : 0.1;
}

// The kernel of a node: run(inputs, output) computes the product into output.data, in whole
// blocks of 4 x 8, then the columns and rows left over.
function create(node, device) {
    const { dtype } = node.output;
    const size = SIZES[dtype];
    const reading = readingOf(node);
    const { count, rows, inner, columns } = reading;
    const epilogue = node.op !== "dense" ? null : (node.attrs.activation === "relu" ? "relu" : "bias");
    const blocks = functionsOf(device, dtype, reading.bjs === 1, epilogue);
    const [ais, aks, bks, bjs] = [reading.ais, reading.aks, reading.bks, reading.bjs].map((stride) => stride * size);
    const [aStep, bStep, cs, cStep] = [reading.aStep, reading.bStep, columns, rows * columns].map((stride) => stride * size);
    const rowsMain = rows - (rows % 4);
    const columnRanges = [[0, columns - (columns % 8)], [columns - (columns % 8), columns - (columns % 2)], [columns - (columns % 2), columns]];
    const calls = [];
    for (const [R, start, end] of [[4, 0, rowsMain], [1, rowsMain, rows]]) {
        BLOCKS.filter(([blockRows]) => blockRows === R).forEach(([, C], index) => {
            const [colStart, colEnd] = columnRanges[index];
            if (start < end && colStart < colEnd && count > 0) {
                calls.push([blocks[`${R}x${C}`], start, end, colStart, colEnd]);
            }
        });
    }
    return {
        "run": (inputs, output) => {
            const [a, b, bias] = inputs.map((input) => input.data);
            const c = output.data;
            const biasAt = bias === undefined ? 0 : bias.byteOffset;
            for (const [block, rowStart, rowEnd, colStart, colEnd] of calls) {
                block(a.byteOffset, ais, aks, b.byteOffset, bks, bjs, c.byteOffset, cs, biasAt, inner, rowStart, rowEnd, colStart, colEnd, count, aStep, bStep, cStep);
            }
            return c;
        }
    };
}

for (const op of ["matmul", "matmulTransposed", "dense"]) {
    registerKernel({ op, "backend": "wasm", "name": `wasm.${op}.simd`, "dtypes": DTYPES, supports, cost, create });
}
