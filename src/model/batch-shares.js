// The shares of a batch on several resources (parallel.js): splitting a batch along its batch
// dimension, a replica on another instance first given the samples it holds there
// (remote/rows.js), or into groups of which a replica may compute several
// (distribution/speed-shares.js); and averaging what the shares gave.

import { getDType } from "../core/dtype/index.js";
import { Tensor, VALUES } from "../core/tensor/index.js";

// Rows [start, start + size) of a tensor along its first axis, as a new tensor.
function rows(tensor, start, size) {
    const values = tensor[VALUES];
    const row = values.length / tensor.shape[0];
    return new Tensor(values.slice(start * row, (start + size) * row), [size, ...tensor.shape.slice(1)], { "dtype": tensor.dtype });
}

/** The rows `positions` of a tensor along its first axis, as a new tensor. */
export function gatherRows(tensor, positions) {
    const values = tensor[VALUES];
    const width = values.length / Math.max(tensor.shape[0], 1);
    const result = new values.constructor(positions.length * width);
    positions.forEach((position, index) => result.set(values.subarray(position * width, (position + 1) * width), index * width));
    return new Tensor(result, [positions.length, ...tensor.shape.slice(1)], { "dtype": tensor.dtype });
}

/**
 * What a run on another instance names of a batch's samples (remote/rows.js), of the rows
 * `positions` (default: all), or undefined for a batch without numbers: { numbers, inputs (the
 * batch's feeds, in order), counts (of x and y), budget, definitions, loader }.
 */
export function namedSamples(batch, built, positions = null) {
    if (batch.numbers === undefined) {
        return undefined;
    }
    const pick = (list) => (positions === null ? list : positions.map((position) => list[position]));
    return {
        "numbers": pick(batch.numbers),
        "inputs": [...built.inputNames, ...built.targetNames, ...(built.sampleWeight === null ? [] : [built.sampleWeight])],
        "counts": { "x": built.inputNames.length, "y": built.targetNames.length },
        "budget": batch.remote ?? 0,
        "definitions": batch.loader ? pick(batch.definitions) : undefined,
        "loader": batch.loader ?? null
    };
}

/**
 * The shares of a batch for `replicas`, of `sizes` samples, as splitBatch() makes them; where its
 * samples have numbers and may stay on other instances (`batch.remote` bytes, data/dataset.js),
 * a replica there gets first the samples it holds, up to its size, and the rest follow in order.
 * The batch is the same; only which replica computes which sample differs. A share for a replica
 * on another instance then has `samples` (namedSamples()), what its run names; with the dataset's
 * `remoteLoader` too.
 */
export function sharesOfBatch(batch, sizes, replicas, built) {
    if (batch.numbers === undefined || !(batch.remote > 0 || batch.loader) || !replicas.some((replica) => replica.rows)) {
        return splitBatch(batch, sizes);
    }
    const taken = new Array(batch.size).fill(false);
    const positions = sizes.map(() => []);
    sizes.forEach((size, index) => {
        batch.numbers.forEach((number, position) => {
            if (positions[index].length < size && !taken[position] && replicas[index].rows?.holds(number)) {
                taken[position] = true;
                positions[index].push(position);
            }
        });
    });
    let next = 0;
    sizes.forEach((size, index) => {
        for (; positions[index].length < size; next++) {
            if (!taken[next]) {
                taken[next] = true;
                positions[index].push(next);
            }
        }
    });
    return positions.flatMap((rows, index) => {
        if (rows.length === 0) {
            return [];
        }
        const share = { index, "size": rows.length, "fed": batch.fed, ...Object.fromEntries(["x", "y", "weights"].map((key) => [key, batch[key].map((tensor) => gatherRows(tensor, rows))])) };
        return [replicas[index].rows ? { ...share, "samples": namedSamples(batch, built, rows) } : share];
    });
}

/**
 * The shares of a batch in groups (distribution/speed-shares.js): `groups` [{ index, group, size }]
 * in the batch's order, each the replica that computes it, the number the group draws its random
 * numbers by, and its samples, cut along the batch dimension in that order. As in sharesOfBatch(),
 * a share for a replica on another instance names its samples where they may stay there.
 */
export function groupedShares(batch, groups, replicas, built) {
    const named = batch.numbers !== undefined && (batch.remote > 0 || batch.loader);
    let start = 0;
    return groups.flatMap(({ index, group, size }) => {
        const from = start;
        start += size;
        if (size === 0) {
            return [];
        }
        const share = { index, group, size, "fed": batch.fed, ...Object.fromEntries(["x", "y", "weights"].map((key) => [key, batch[key].map((tensor) => rows(tensor, from, size))])) };
        return [named && replicas[index].rows ? { ...share, "samples": namedSamples(batch, built, Array.from({ "length": size }, (_, row) => from + row)) } : share];
    });
}

/**
 * Splits a batch ({ size, x, y, weights }) into shares of `sizes` samples along the batch dimension:
 * [{ index, size, x, y, weights, fed }]; a share of no samples is left out. The tensors are new, for the caller
 * to free, but `fed`, the batch's own (feeds.js).
 */
export function splitBatch(batch, sizes) {
    const shares = [];
    let start = 0;
    sizes.forEach((size, index) => {
        if (size > 0) {
            const [x, y, weights] = [batch.x, batch.y, batch.weights].map((tensors) => tensors.map((tensor) => rows(tensor, start, size)));
            shares.push({ index, size, x, y, weights, "fed": batch.fed });
        }
        start += size;
    });
    return shares;
}

/**
 * The mean of the shares' values (tensors of one shape and dtype), weighted by their sizes, in
 * float64, rounded to `dtype` once (default: theirs; gradients that travelled narrower are
 * averaged into the update's). Values that are not floats (a count, say) cannot be averaged: the
 * first share's, the primary's, are taken.
 */
export function weightedMean(tensors, sizes, dtype = tensors[0].dtype) {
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
    return new Tensor(sums, [...first.shape], { dtype });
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
