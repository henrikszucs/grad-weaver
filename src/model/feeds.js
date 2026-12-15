// The feeds of a model's steps: the tensors of a batch for the graph inputs of the model inputs
// and targets, and the samples' weights; the runtime's errors about such inputs, told in the
// model's terms; and the scalars that steps give back, and the mean losses they make. Used by the
// runner (runner.js).

import { Tensor, VALUES } from "../core/tensor/index.js";
import { objectiveWeightInput } from "./build/index.js";

/**
 * A batch of a dataset with the samples' weights that the model takes (`sampleWeight`, its graph
 * input or null): 1 for each where the loader gave none. Weights that a model would ignore are
 * refused, and the batch freed. Changes the batch in place, so that its dispose() frees them too.
 */
export function weighBatch(batch, sampleWeight) {
    if (sampleWeight === null && batch.weights.length > 0) {
        batch.dispose();
        throw new TypeError("The dataset's samples have a \"weight\", but the model takes none: create it with \"sampleWeights\": true.");
    }
    if (sampleWeight !== null && batch.weights.length === 0) {
        batch.weights.push(new Tensor(new Float32Array(batch.size).fill(1), [batch.size]));
    }
    return batch;
}

/** The graph inputs of a batch's targets, and of its samples' weights where the model takes them. */
export function targetFeeds(batch, { targetNames, sampleWeight }) {
    const feeds = Object.fromEntries(targetNames.map((name, position) => [name, batch.y[position]]));
    return sampleWeight === null ? feeds : { ...feeds, [sampleWeight]: batch.weights[0] };
}

/**
 * What a training step of a model with phases is fed its objectives' weights with (build/
 * phases.js), as they are now (`built.parts.lossWeights`): new tensors by graph input, which the
 * step's batch holds as `fed` and is freed with (steps.js). Nothing for another model.
 */
export function objectiveWeightFeeds(built) {
    return Object.fromEntries((built.phases ? built.parts.lossWeights : []).map((weight, position) => [objectiveWeightInput(position), new Tensor([weight], [], { "dtype": "float64" })]));
}

/**
 * The feeds of a batch for a model (`built`, what model/build makes): its "x" tensors for the model
 * inputs, its "y" tensors for the targets, its weights, and what else it is `fed` (a share of a
 * batch as the batch: batch-shares.js).
 */
export function batchFeeds(batch, built) {
    const { inputNames, targetNames } = built;
    if (batch.x.length !== inputNames.length || batch.y.length !== targetNames.length) {
        // A model with phases takes targets only for the outputs that its metrics measure.
        const takes = built.parts?.phases ? `takes ${targetNames.length} target(s), one for each output that a metric measures` : `${targetNames.length} output(s)`;
        throw new RangeError(`The model has ${inputNames.length} input(s) and ${takes}, but a sample has ${batch.x.length} "x" and ${batch.y.length} "y" tensor(s).`);
    }
    return { ...Object.fromEntries(inputNames.map((name, position) => [name, batch.x[position]])), ...targetFeeds(batch, built), ...batch.fed };
}

/**
 * The mean losses of `samples` samples from a step's sums (finishModel()), or those of several
 * steps added up: each sum over the samples' weights in that loss, where they have any
 * (`lossDivisors`), or over their number. 0 where every weight is 0.
 */
export function meanLosses(sums, samples, lossDivisors) {
    return lossDivisors.map((divisor, position) => {
        const total = divisor === null ? samples : sums[divisor];
        return sums[position] / (total === 0 ? 1 : total);
    });
}

// Rewrites the runtime's errors about graph inputs in the model's terms.
export function describeFeedError(error) {
    const feed = error?.feed;
    const match = /^(input|target):(.*)$/.exec(feed?.name ?? "");
    if (!match) {
        return error;
    }
    const subject = match[1] === "input"
        ? `Model input "${match[2]}"`
        : `The target for model output ${match[2]} ("y")`;
    const message = feed.what === "tensor"
        ? `${subject} needs a Tensor.`
        : `${subject} expects ${feed.what} ${feed.expected} (with the batch dimension), but the data has ${feed.actual}.`;
    return new error.constructor(message, { "cause": error });
}

// Reads scalar results (tensors on the host) as numbers and frees their tensors.
export function valuesOf(tensors) {
    return tensors.map((tensor) => {
        const value = tensor[VALUES][0];
        tensor.dispose();
        return value;
    });
}
