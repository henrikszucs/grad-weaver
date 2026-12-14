// The shares of a batch on several resources (parallel.js): splitting a batch along its batch
// dimension, and averaging what the shares gave.

import { getDType } from "../core/dtype/index.js";
import { Tensor, VALUES } from "../core/tensor/index.js";

// Rows [start, start + size) of a tensor along its first axis, as a new tensor.
function rows(tensor, start, size) {
    const values = tensor[VALUES];
    const row = values.length / tensor.shape[0];
    return new Tensor(values.slice(start * row, (start + size) * row), [size, ...tensor.shape.slice(1)], { "dtype": tensor.dtype });
}

/**
 * Splits a batch ({ size, x, y, weights }) into shares of `sizes` samples along the batch dimension:
 * [{ index, size, x, y, weights }]; a share of no samples is left out. The tensors are new, for the caller
 * to free.
 */
export function splitBatch(batch, sizes) {
    const shares = [];
    let start = 0;
    sizes.forEach((size, index) => {
        if (size > 0) {
            const [x, y, weights] = [batch.x, batch.y, batch.weights].map((tensors) => tensors.map((tensor) => rows(tensor, start, size)));
            shares.push({ index, size, x, y, weights });
        }
        start += size;
    });
    return shares;
}

/**
 * The mean of the shares' values (tensors of one shape and dtype), weighted by their sizes, in
 * float64, rounded to the dtype once. Values that are not floats (a count, say) cannot be
 * averaged: the first share's, the primary's, are taken.
 */
export function weightedMean(tensors, sizes) {
    const [first] = tensors;
    if (getDType(first.dtype).kind !== "float") {
        return new Tensor(first[VALUES].slice(), [...first.shape], { "dtype": first.dtype });
    }
    const total = sizes.reduce((sum, size) => sum + size, 0);
    const sums = new Float64Array(first[VALUES].length);
    tensors.forEach((tensor, position) => {
        const values = tensor[VALUES];
        for (let i = 0; i < sums.length; i++) {
            sums[i] += sizes[position] * values[i];
        }
    });
    for (let i = 0; i < sums.length; i++) {
        sums[i] /= total;
    }
    return new Tensor(sums, [...first.shape], { "dtype": first.dtype });
}

/** The element-wise sum of arrays of one length and type (the replicas' metric accumulators). */
export function addedUp(parts) {
    const sum = new parts[0].constructor(parts[0].length);
    for (const part of parts) {
        part.forEach((value, index) => {
            sum[index] += value;
        });
    }
    return sum;
}
