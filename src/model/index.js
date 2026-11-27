// Public gw.model: creating and running models.

import { defaultResource, getResource } from "../backend/registry.js";
import { Executable } from "../core/runtime/executable.js";
import { VariableStore } from "../core/runtime/variables.js";
import { Tensor, VALUES } from "../core/tensor.js";
import { BATCHES, Dataset } from "../data/dataset.js";
import { buildModel, LEARNING_RATE } from "./build.js";

const ASYNC_DISPOSE = Symbol.asyncDispose ?? Symbol.for("Symbol.asyncDispose");

function notYet(what) {
    return new Error(`${what} is not implemented yet. See docs/plans/ for the milestones.`);
}

// Gives timers and rendering a chance to run. Training steps are synchronous on the "js"
// backend, so without this a long fit() would block the thread it runs on from start to end.
const pause = typeof setImmediate === "function"
    ? () => new Promise((resolve) => setImmediate(resolve))
    : () => new Promise((resolve) => setTimeout(resolve, 0));

export class Model {
    #built;
    #variables;
    #resources;
    // The compiled steps: train, evaluate, predict and metrics.
    #steps;
    // The batch size of the last training step, for plan().
    #lastBatch = 1;
    #step = 0;
    #disposed = false;
    // Calls on one model run one after the other, in the order they were made.
    #queue = Promise.resolve();
    // Greater than 0 while a callback of fit() runs; calls made from it run at once.
    #insideCallback = 0;
    #lastPause = 0;

    // Use gw.model.create().
    constructor(built, resources, compile = {}) {
        this.#built = built;
        this.#variables = new VariableStore(built.graph);
        this.#resources = resources;
        // Planning happens here, so a step that cannot be compiled fails in model.create().
        const { backend, device } = getResource(resources[0]);
        const options = { backend, device, "kernels": compile.kernels ?? {}, "fusion": compile.fusion ?? true };
        const { graph } = built;
        this.#steps = {
            "train": new Executable(graph, built.train, options),
            "evaluate": new Executable(graph, built.evaluate, options),
            "predict": new Executable(graph, built.predict, options),
            "metrics": new Executable(graph, { "fetches": built.metricResults }, options)
        };
    }

    /**
     * Trains the model.
     * @param dataset a gw.data.Dataset
     * @param options
     * - epochs:         passes over the dataset
     * - validationData: a Dataset to evaluate after every epoch
     * - signal:         an AbortSignal; training stops after the current step
     * - callbacks:      { onEpochEnd(epoch, logs), onBatchEnd(batch, logs) }; fit() waits for
     *                   a callback that returns a Promise
     * Resolves to one logs entry per finished epoch:
     * { losses: { train, val }, metrics: { train, val } }.
     */
    fit(dataset, options = {}) {
        return this.#enqueue(async () => {
            const { epochs, validationData, signal, callbacks = {} } = options;
            if (!Number.isInteger(epochs) || epochs < 1) {
                throw new TypeError("fit() needs \"epochs\": a positive integer.");
            }
            requireDataset(dataset, "fit()");
            if (validationData !== undefined) {
                requireDataset(validationData, "\"validationData\"");
            }

            const history = [];
            for (let epoch = 0; epoch < epochs; epoch++) {
                const train = await this.#pass(dataset, epoch, true, signal, callbacks.onBatchEnd);
                if (train === null) {
                    break;   // stopped by the signal
                }
                const logs = {
                    "losses": { "train": train.losses, "val": [] },
                    "metrics": { "train": train.metrics, "val": [] }
                };
                if (validationData) {
                    const validation = await this.#pass(validationData, 0, false, signal);
                    if (validation === null) {
                        break;
                    }
                    logs.losses.val = validation.losses;
                    logs.metrics.val = validation.metrics;
                }
                history.push(logs);
                await this.#callback(callbacks.onEpochEnd, epoch, logs);
                if (signal?.aborted) {
                    break;
                }
            }
            return history;
        });
    }

    // Measures the model on a dataset. Resolves to { losses, metrics }.
    evaluate(dataset) {
        return this.#enqueue(async () => {
            requireDataset(dataset, "evaluate()");
            return this.#pass(dataset, 0, false);
        });
    }

    /**
     * Runs the model on inputs that include the batch dimension.
     * Takes a tensor and resolves to a tensor, or takes an array (one tensor per model input)
     * and resolves to an array (one per model output). The caller owns the results.
     */
    predict(input) {
        return this.#enqueue(async () => {
            const { inputNames } = this.#built;
            const inputs = Array.isArray(input) ? input : [input];
            if (inputs.length !== inputNames.length) {
                throw new RangeError(`predict() needs ${inputNames.length} input tensor(s), but got ${inputs.length}.`);
            }
            const feeds = Object.fromEntries(inputNames.map((name, index) => [name, inputs[index]]));
            const outputs = this.#steps.predict.run({ feeds, "variables": this.#variables });
            return Array.isArray(input) ? outputs : outputs[0];
        });
    }

    // Saving and loading: milestone 5.
    async export() {
        throw notYet("Model.export()");
    }

    async loadWeights() {
        throw notYet("Model.loadWeights()");
    }

    /**
     * Shows what the compiler chose for the training step on a resource (default: the primary
     * one): for every unit of work its op, the layer it comes from, the kernel, and the dtype
     * it is stored and calculated in; and the device memory the step needs, in bytes.
     * The memory is for the batch size of the last training step (1 before any training).
     */
    plan(resourceId) {
        if (this.#disposed) {
            throw new Error("This model has been disposed.");
        }
        if (resourceId !== undefined && !this.#resources.includes(resourceId)) {
            throw new Error(`This model does not run on resource "${resourceId}". Its resources: ${this.#resources.join(", ")}.`);
        }
        return this.#steps.train.plan(this.#lastBatch);
    }

    // Frees the model's weights and state. Safe to call more than once.
    dispose() {
        return this.#enqueue(async () => {
            if (!this.#disposed) {
                Object.values(this.#steps).forEach((step) => step.dispose());
            }
            this.#disposed = true;
            this.#variables = null;
        }, { "allowDisposed": true });
    }

    [ASYNC_DISPOSE]() {
        return this.dispose();
    }

    // One pass over a dataset: an epoch of training, or an evaluation.
    // Resolves to { losses, metrics } (means over all samples), or null if the signal stopped it.
    async #pass(dataset, epoch, training, signal, onBatchEnd) {
        const { optimizer, inputNames, targetNames, metricVariables } = this.#built;
        const step = training ? this.#steps.train : this.#steps.evaluate;
        const lossCount = (training ? this.#built.train : this.#built.evaluate).fetches.length;

        // Metrics describe one pass, so their accumulators start from zero.
        metricVariables.forEach((name) => this.#variables.reset(name));

        const sums = new Array(lossCount).fill(0);
        let samples = 0;
        let index = 0;
        for await (const batch of dataset[BATCHES](epoch)) {
            let learningRate = null;
            let losses;
            try {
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
                if (training) {
                    learningRate = new Tensor([optimizer.learningRateAt(this.#step)], []);
                    feeds[LEARNING_RATE] = learningRate;
                }
                losses = this.#values(step.run({ feeds, "variables": this.#variables }));
            } catch (error) {
                throw describeFeedError(error);
            } finally {
                learningRate?.dispose();
                batch.dispose();
            }
            if (training) {
                this.#step++;
                this.#lastBatch = batch.size;
            }
            losses.forEach((sum, position) => {
                sums[position] += sum;
            });
            samples += batch.size;

            if (onBatchEnd) {
                await this.#callback(onBatchEnd, index, {
                    "losses": losses.map((sum) => sum / batch.size),
                    "metrics": this.#metrics()
                });
            }
            index++;
            if (signal?.aborted) {
                return null;
            }
            // Give control back to the event loop now and then.
            if (Date.now() - this.#lastPause > 16) {
                await pause();
                this.#lastPause = Date.now();
            }
        }
        if (samples === 0) {
            throw new Error("The dataset produced no batches. Add data definitions with dataset.add(), and check \"dropRemainder\".");
        }
        return { "losses": sums.map((sum) => sum / samples), "metrics": this.#metrics() };
    }

    // The current value of every metric, from its accumulators.
    #metrics() {
        if (this.#built.metricResults.length === 0) {
            return [];
        }
        return this.#values(this.#steps.metrics.run({ "variables": this.#variables }));
    }

    // Reads scalar results as numbers and frees their tensors.
    #values(tensors) {
        return tensors.map((tensor) => {
            const value = tensor[VALUES][0];
            tensor.dispose();
            return value;
        });
    }

    async #callback(callback, ...args) {
        if (typeof callback !== "function") {
            return;
        }
        this.#insideCallback++;
        try {
            await callback(...args);
        } finally {
            this.#insideCallback--;
        }
    }

    // Runs `task` after the calls made before it. A call made from inside a callback of fit()
    // runs at once instead: fit() is waiting for that callback, so queueing would never finish.
    #enqueue(task, { allowDisposed = false } = {}) {
        const guarded = async () => {
            if (this.#disposed && !allowDisposed) {
                throw new Error("This model has been disposed.");
            }
            for (const id of this.#resources) {
                getResource(id);   // throws if the resource was removed
            }
            return task();
        };
        if (this.#insideCallback > 0) {
            return guarded();
        }
        const result = this.#queue.then(guarded);
        this.#queue = result.catch(() => {});
        return result;
    }
}

function requireDataset(dataset, what) {
    if (!(dataset instanceof Dataset)) {
        throw new TypeError(`${what} needs a gw.data.Dataset.`);
    }
}

// Rewrites the interpreter's errors about graph inputs in the model's terms.
function describeFeedError(error) {
    const match = /^Input "(input|target):([^"]*)" expects (shape|dtype) (.*), but got (.*)\.$/.exec(error?.message ?? "");
    if (!match) {
        return error;
    }
    const [, kind, name, what, expected, actual] = match;
    const subject = kind === "input"
        ? `Model input "${name}"`
        : `The target for model output ${name} ("y")`;
    return new error.constructor(`${subject} expects ${what} ${expected} (with the batch dimension), but the data has ${actual}.`, { "cause": error });
}

/**
 * Creates a model.
 * @param options
 * - inputs:      the input layers
 * - outputs:     the output layers (or layer.output(index))
 * - losses:      one loss per output
 * - optimizer:   an optimizer
 * - metrics:     default none
 * - lossWeights: one weight per loss. Default 1 for each.
 * - resources:   resource ids. Default: a "js" resource, added if needed.
 * - compile:     { kernels, fusion }: force a kernel for an op by name, or turn element-wise
 *                fusion off. For debugging.
 */
export async function create(options) {
    let resources = options?.resources;
    if (resources === undefined) {
        resources = [await defaultResource()];
    }
    if (!Array.isArray(resources) || resources.length === 0) {
        throw new TypeError("model.create(): \"resources\" must be a non-empty array of resource ids.");
    }
    resources.forEach((id) => getResource(id));
    if (resources.length > 1) {
        throw notYet("Training on several resources");
    }
    const compile = options.compile ?? {};
    for (const name of Object.keys(compile)) {
        if (name !== "kernels" && name !== "fusion") {
            throw notYet(`The compile option "${name}"`);
        }
    }
    return new Model(buildModel(options), [...resources], compile);
}

// Loading a saved model: milestone 5.
export async function load() {
    throw notYet("gw.model.load()");
}
