// Linear algebra ops.

import { getDType } from "../../core/dtype/index.js";
import { batchCount, batchFactor, batchTimes, isBatch } from "../../core/graph/batch.js";
import { formatDimension, formatShape, sameShape, sizeOf } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, productGradient, zerosOf } from "./rules.js";

/**
 * The shape of a matrix product, in one of three forms:
 * - two matrices: [rows, inner] and [inner, columns] give [rows, columns];
 * - a matrix applied to the last axis: [..., rows, inner] and [inner, columns] give
 *   [..., rows, columns], as if a's leading dimensions were more rows (a Dense layer on a
 *   sequence);
 * - a batch of products: [..., rows, inner] and [..., inner, columns], with the same leading
 *   dimensions on both, give [..., rows, columns] (attention: a product per sample and head).
 * The batch dimension may be any dimension of a, and a leading dimension or the rows of b, but
 * not b's columns; a result has at most one batch dimension.
 */
function matmulShape(a, b) {
    const fail = (why) => new RangeError(`"matmul" ${why}, but got shapes ${formatShape(a)} and ${formatShape(b)}.`);
    if (a.length < 2 || b.length < 2) {
        throw fail("takes matrices, of two dimensions or more");
    }
    if (b.length > 2 && (a.length !== b.length || !sameShape(a.slice(0, -2), b.slice(0, -2)))) {
        throw fail("multiplies batches of matrices only with the same leading dimensions on both (or a matrix of two dimensions as the second)");
    }
    if (a.at(-1) !== b.at(-2)) {
        throw new RangeError(`"matmul" shapes ${formatShape(a)} and ${formatShape(b)} do not match: ${formatDimension(a.at(-1))} columns against ${formatDimension(b.at(-2))} rows.`);
    }
    if (isBatch(b.at(-1))) {
        throw fail("does not allow the batch dimension as the columns of the second matrix");
    }
    const result = [...a.slice(0, -1), b.at(-1)];
    if (batchCount(result) > 1) {
        throw fail("would give a result with two batch dimensions");
    }
    return result;
}

// The transpose of the last two dimensions: of each matrix of a batch.
function swapped(ops, x) {
    const rank = x.shape.length;
    return ops.transpose(x, rank === 2 ? null : [...Array.from({ "length": rank - 2 }, (_, axis) => axis), rank - 1, rank - 2]);
}

// x [..., columns] as one matrix [rows, columns]: its leading dimensions become rows. A batch
// dimension among them is moved to the front first, so that it can take in the others. The
// shape is written out rather than left to a -1, which a dimension of 0 would leave open. null
// where there are no rows whatever the batch size: a dimension of 0 next to the batch dimension.
function asRows(ops, x) {
    const rank = x.shape.length;
    const at = x.shape.slice(0, -1).findIndex(isBatch);
    const front = at > 0 ? ops.transpose(x, [at, ...Array.from({ "length": rank }, (_, axis) => axis).filter((axis) => axis !== at)]) : x;
    const leading = front.shape.slice(0, -1);
    const columns = front.shape.at(-1);
    if (at < 0) {
        return ops.reshape(front, [sizeOf(leading), columns]);
    }
    const rest = sizeOf(leading.slice(1));
    return rest === 0 ? null : ops.reshape(front, [batchTimes(batchFactor(leading[0]) * rest), columns]);
}

// d/da = g * b^T, in a's form. Where the batch dimension is the inner one, b^T would have it as
// its columns, which the shape rule does not allow; (b * g^T)^T is the same matrix.
function gradientOfA(ops, a, b, g, accumulate) {
    if (!isBatch(b.shape.at(-2))) {
        return ops.matmul(g, swapped(ops, b), accumulate);
    }
    if (b.shape.length > 2) {
        return swapped(ops, ops.matmul(b, swapped(ops, g), accumulate));
    }
    // A matrix applied to the last axis: g has no batch dimension here (a's is the inner one).
    const rows = g.shape.length > 2 ? ops.reshape(g, [sizeOf(g.shape.slice(0, -1)), g.shape.at(-1)]) : g;
    const product = ops.transpose(ops.matmul(b, ops.transpose(rows), accumulate));
    return g.shape.length > 2 ? ops.reshape(product, [...a.shape]) : product;
}

// d/db = a^T * g, in b's form. For a matrix applied to the last axis of a, every row of a and g
// adds to it: a and g become matrices of all their rows (with no copy where the batch dimension
// is first), so that no batch of products has to be added up afterwards. Without rows, nothing
// adds to it.
function gradientOfB(ops, a, b, g, accumulate) {
    if (b.shape.length > 2 || a.shape.length === 2) {
        return ops.matmul(swapped(ops, a), g, accumulate);
    }
    const [rowsOfA, rowsOfG] = [asRows(ops, a), asRows(ops, g)];
    if (!rowsOfA || !rowsOfG) {
        return zerosOf(ops, b.shape, g.dtype);
    }
    return ops.matmul(ops.transpose(rowsOfA), rowsOfG, accumulate);
}

/**
 * The layout of a matrix product with concrete shapes, for every kernel of matmul and of the ops
 * built on it: `count` products of [rows, inner] and [inner, columns]. Where b is a matrix, a's
 * leading dimensions are more rows and there is one product; for a batch of products, each
 * product's matrices follow one another in a and b.
 */
export function productLayout(a, b) {
    const batched = b.length > 2;
    return {
        "count": batched ? sizeOf(a.slice(0, -2)) : 1,
        "rows": batched ? a.at(-2) : sizeOf(a.slice(0, -1)),
        "inner": a.at(-1),
        "columns": b.at(-1),
        batched
    };
}

// True if a transpose by `axes` (null: none) of a tensor of `shape` swaps a matrix's two axes,
// which the CPU kernels of matmulTransposed read where it is, without making the transpose.
export const swapsMatrix = (axes, shape) => axes !== null && shape.length === 2 && axes[0] === 1 && axes[1] === 0;

// What a product's float sums are added up in (its `accumulate` attribute, which matmul,
// matmulTransposed and dense have): "float64", the default, each sum rounded once when stored; or
// "float32", every product and every addition rounded to float32, as a GPU sums, which the CPU
// kernels make about twice as fast (the compile option `accumulate`, decision 1 of the
// inference-speed plan). Sums of float64 values, and of integers, are not affected.
export const ACCUMULATE = { "accumulate": { "type": "string", "default": "float64" } };

// True if a product or convolution whose result is of `dtype` sums in float32: its `accumulate`
// says so, and the dtype is a float other than float64. Integers of every width sum exactly.
export const sumsInFloat32 = (attrs, dtype) => attrs.accumulate === "float32" && dtype !== "float64" && getDType(dtype).kind === "float";

// Checks a product's `accumulate`.
export function requireAccumulate(name, { accumulate }) {
    if (accumulate !== "float64" && accumulate !== "float32") {
        throw new TypeError(`${name}: "accumulate" must be "float64" or "float32", not "${accumulate}".`);
    }
}

defineOp({
    "name": "matmul",
    "inputs": ["a", "b"],
    "attrs": ACCUMULATE,
    "args": ["accumulate"],
    "shape": ([a, b], attrs = {}) => {
        requireAccumulate("matmul", { "accumulate": "float64", ...attrs });
        return matmulShape(a, b);
    },
    "dtype": ([a, b]) => arithmetic(a, b),
    "grad": (ops, [a, b], [output], [given], { accumulate }) => {
        const g = productGradient(ops, given, output);
        return [gradientOfA(ops, a, b, g, accumulate), gradientOfB(ops, a, b, g, accumulate)];
    }
});
