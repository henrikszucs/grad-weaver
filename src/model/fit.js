// Model.fit()'s epochs: an epoch of training over the dataset (a pass of the runner, runner.js),
// then an evaluation on the validation data if there is one, then the user's callback, until the
// epochs are done or training is stopped.

import { requireOptions } from "../core/options.js";
import { requireDataset } from "./checks.js";

/**
 * Trains for `options.epochs` epochs (see Model.fit() for the options). Resolves to one logs entry
 * per finished epoch: { losses: { train, val }, metrics: { train, val } }.
 * - runner:   the model's Runner
 * - stopped:  stopped(signal) is true if training should stop
 * - callback: callback(each, ...args) runs a callback of the user's through the call queue
 */
export async function fit(runner, dataset, options, { stopped, callback }) {
    const { epochs, validationData, signal } = requireOptions(options, ["epochs", "validationData", "signal", "callbacks"], "The options of fit()");
    const callbacks = requireOptions(options.callbacks ?? {}, ["onEpochEnd", "onBatchEnd"], "\"callbacks\"");
    if (!Number.isInteger(epochs) || epochs < 1) {
        throw new TypeError("fit() needs \"epochs\": a positive integer.");
    }
    requireDataset(dataset, "fit()");
    if (validationData !== undefined) {
        requireDataset(validationData, "\"validationData\"");
    }
    const stop = () => stopped(signal);

    const history = [];
    for (let epoch = 0; epoch < epochs; epoch++) {
        const train = await runner.pass(dataset, { "training": true, "stopped": stop, "onBatchEnd": callbacks.onBatchEnd, callback });
        if (train === null) {
            break;   // stopped
        }
        runner.countEpoch();
        const logs = {
            "losses": { "train": train.losses, "val": [] },
            "metrics": { "train": train.metrics, "val": [] }
        };
        if (validationData) {
            const validation = await runner.pass(validationData, { "stopped": stop });
            if (validation === null) {
                break;
            }
            logs.losses.val = validation.losses;
            logs.metrics.val = validation.metrics;
        }
        history.push(logs);
        await callback(callbacks.onEpochEnd, epoch, logs);
        if (stop()) {
            break;
        }
    }
    return history;
}
