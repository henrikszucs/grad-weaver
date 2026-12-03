// The feeds of a model's steps: the tensors of a batch for the graph inputs of the model inputs
// and targets, and the runtime's errors about such inputs, told in the model's terms; and the
// scalars that steps give back. Used by the runner (runner.js).

import { VALUES } from "../core/tensor/index.js";

// The feeds of a batch: its "x" tensors for the model inputs, its "y" tensors for the targets.
export function batchFeeds(batch, inputNames, targetNames) {
    if (batch.x.length !== inputNames.length || batch.y.length !== targetNames.length) {
        throw new RangeError(`The model has ${inputNames.length} input(s) and ${targetNames.length} output(s), but a sample has ${batch.x.length} "x" and ${batch.y.length} "y" tensor(s).`);
    }
    const feeds = {};
    inputNames.forEach((name, position) => {
        feeds[name] = batch.x[position];
    });
    targetNames.forEach((name, position) => {
        feeds[name] = batch.y[position];
    });
    return feeds;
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
