// Model.fit()'s epochs: an epoch of training over the dataset (a pass of the runner, runner.js),
// then an evaluation on the validation data if there is one, then the helpers that watch the
// results (monitor.js), then the user's callback, until the epochs are done or training is stopped.

import { requireOptions } from "../core/options.js";
import { requireDataset } from "./checks.js";
import { earlyStopping, reduceOnPlateau } from "./monitor.js";

/**
 * Trains for `options.epochs` epochs (see Model.fit() for the options). Resolves to one logs entry
 * per finished epoch: { losses: { train, val }, metrics: { train, val }, learningRate }.
 * - built:    what model/build made of the model
 * - runner:   its Runner
 * - stopped:  stopped(signal) is true if training should stop: the signal was aborted, or the
 *             model disposed, which alone makes stopped() true
 * - callback: callback(each, ...args) runs a callback of the user's through the call queue
 */
export async function fit(built, runner, dataset, options, { stopped, callback }) {
    const { epochs, validationData, signal } = requireOptions(options, ["epochs", "validationData", "earlyStopping", "reduceOnPlateau", "signal", "callbacks"], "The options of fit()");
    const callbacks = requireOptions(options.callbacks ?? {}, ["onEpochEnd", "onBatchEnd"], "\"callbacks\"");
    if (!Number.isInteger(epochs) || epochs < 1) {
        throw new TypeError("fit() needs \"epochs\": a positive integer.");
    }
    requireDataset(dataset, "fit()");
    if (validationData !== undefined) {
        requireDataset(validationData, "\"validationData\"");
    }
    const stopping = earlyStopping(built, runner, options.earlyStopping);
    const plateau = reduceOnPlateau(built, runner, options.reduceOnPlateau);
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
            "metrics": { "train": train.metrics, "val": [] },
            "learningRate": runner.counters.learningRate
        };
        let results = train;
        if (validationData) {
            const validation = await runner.pass(validationData, { "stopped": stop });
            if (validation === null) {
                break;
            }
            logs.losses.val = validation.losses;
            logs.metrics.val = validation.metrics;
            results = validation;
        }
        history.push(logs);
        // Before the callback, which may change the weights, or save a checkpoint: the weights kept
        // are those that gave the results, and a checkpoint has the rate of the next epoch.
        const stalled = await stopping.epochEnd(results);
        plateau.epochEnd(results);
        await callback(callbacks.onEpochEnd, epoch, logs);
        if (stalled || stop()) {
            break;
        }
    }
    if (!stopped()) {
        stopping.end();
    }
    return history;
}
