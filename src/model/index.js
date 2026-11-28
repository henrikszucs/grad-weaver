// Public gw.model: creating and running models.

import { defaultResource, getResource } from "../backend/registry.js";
import { summarize } from "../core/compiler/diagnostics.js";
import { Executable } from "../core/runtime/executable.js";
import { DeviceVariableStore, VariableStore } from "../core/runtime/variables.js";
import { Tensor, VALUES } from "../core/tensor.js";
import { BATCHES, Dataset } from "../data/dataset.js";
import { CompileError, notImplemented as notYet, ResourceLostError } from "../errors.js";
import { buildModel, LEARNING_RATE } from "./build.js";

const ASYNC_DISPOSE = Symbol.asyncDispose ?? Symbol.for("Symbol.asyncDispose");

// Gives timers and rendering a chance to run. Training steps are synchronous on the "js"
// backend, so without this a long fit() would block the thread it runs on from start to end.
// (On a GPU, each step waits for the device anyway.)
const pause = typeof setImmediate === "function"
    ? () => new Promise((resolve) => setImmediate(resolve))
    : () => new Promise((resolve) => setTimeout(resolve, 0));

function requireObject(value, what) {
    if (value === null || typeof value !== "object") {
        throw new TypeError(`${what} must be an object.`);
    }
    return value;
}

export class Model {
    #built;
    #variables;
    #resources;
    // The device of the primary resource, as it was when the model was created.
    #device;
    // The compiled steps: train, evaluate, predict and metrics.
    #steps;
    // The batch size of the last training step, for plan().
    #lastBatch = 1;
    // Training steps so far: what a learning-rate schedule is given.
    #step = 0;
    // Training epochs so far, over all calls of fit(): what a shuffled dataset orders by.
    #epoch = 0;
    // True once dispose() was called; the memory is freed when nothing runs any more.
    #disposed = false;
    #freed = false;
    // Calls on one model run one after the other, in the order they were made.
    #queue = Promise.resolve();
    // Greater than 0 while a callback of fit() runs; calls made meanwhile run at once.
    #insideCallback = 0;
    // Calls that are running (more than one only through callbacks).
    #running = 0;
    #lastPause = 0;

    // Use gw.model.create().
    constructor(built, resources, compile = {}) {
        if (!built?.graph || !Array.isArray(resources)) {
            throw new TypeError("A model is created with gw.model.create().");
        }
        this.#built = built;
        this.#resources = resources;
        // Planning happens here, so a step that cannot be compiled fails in model.create().
        const { backend, device } = getResource(resources[0]);
        this.#device = device;
        // On a GPU, weights and optimizer state stay in the device's memory between steps.
        this.#variables = device.hostMemory === false ? new DeviceVariableStore(built.graph, device) : new VariableStore(built.graph);
        const options = { backend, device, "kernels": compile.kernels ?? {}, "fusion": compile.fusion ?? true, "resource": resources[0] };
        const { graph } = built;
        const steps = { "train": built.train, "evaluate": built.evaluate, "predict": built.predict, "metrics": { "fetches": built.metricResults } };
        if (built.master) {
            // With master weights: the same evaluation and prediction with the masters themselves.
            steps.evaluateMaster = built.master.evaluate;
            steps.predictMaster = built.master.predict;
        }
        // Every step is compiled, so that a CompileError lists the problems of all of them.
        this.#steps = {};
        const errors = new Map();
        for (const [name, step] of Object.entries(steps)) {
            try {
                this.#steps[name] = new Executable(graph, step, options);
            } catch (error) {
                if (!(error instanceof CompileError)) {
                    Object.values(this.#steps).forEach((executable) => executable.dispose());
                    throw error;
                }
                error.diagnostics.forEach((diagnostic) => errors.set(diagnostic.message, diagnostic));
            }
        }
        if (errors.size > 0) {
            Object.values(this.#steps).forEach((executable) => executable.dispose());
            throw new CompileError([...errors.values()]);
        }
    }

    /**
     * Trains the model.
     * @param dataset a gw.data.Dataset
     * @param options
     * - epochs:         passes over the dataset
     * - validationData: a Dataset to evaluate after every epoch
     * - signal:         an AbortSignal; training stops before the next step
     * - callbacks:      { onEpochEnd(epoch, logs), onBatchEnd(batch, logs) }; fit() waits for
     *                   a callback that returns a Promise
     * Resolves to one logs entry per finished epoch:
     * { losses: { train, val }, metrics: { train, val } }.
     * Disposing the model from a callback stops training in the same way as the signal.
     */
    fit(dataset, options = {}) {
        return this.#enqueue(async () => {
            const { epochs, validationData, signal } = requireObject(options, "The options of fit()");
            const callbacks = requireObject(options.callbacks ?? {}, "\"callbacks\"");
            if (!Number.isInteger(epochs) || epochs < 1) {
                throw new TypeError("fit() needs \"epochs\": a positive integer.");
            }
            requireDataset(dataset, "fit()");
            if (validationData !== undefined) {
                requireDataset(validationData, "\"validationData\"");
            }

            const history = [];
            for (let epoch = 0; epoch < epochs; epoch++) {
                // The epoch number continues over calls of fit(), so that a shuffled dataset
                // comes in a new order every epoch, not in the same orders for every call.
                const train = await this.#pass(dataset, this.#epoch, true, signal, callbacks.onBatchEnd);
                if (train === null) {
                    break;   // stopped
                }
                this.#epoch++;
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
                if (this.#stopped(signal)) {
                    break;
                }
            }
            return history;
        });
    }

    /**
     * Measures the model on a dataset. Resolves to { losses, metrics }.
     * - options.weights: "declared" (default): the weights in the dtypes they were declared
     *   in, as every forward pass uses them; "master": the float32 master weights of narrow
     *   variables, unrounded. The difference between the two is what the narrow dtypes cost.
     *   A model without master weights gives the same results either way.
     */
    evaluate(dataset, options = {}) {
        return this.#enqueue(async () => {
            requireDataset(dataset, "evaluate()");
            const result = await this.#pass(dataset, 0, false, undefined, undefined, this.#stepFor("evaluate", options, "evaluate()"));
            if (result === null) {
                // Without a signal, only dispose() stops a pass: from a callback of fit(),
                // while this evaluation was waiting for its data.
                throw new Error("This model was disposed during evaluate().");
            }
            return result;
        });
    }

    /**
     * Runs the model on inputs that include the batch dimension.
     * Takes a tensor and resolves to a tensor, or takes an array (one tensor per model input)
     * and resolves to an array (one per model output). The caller owns the results.
     * - options.weights: "declared" (default) or "master"; see evaluate().
     */
    predict(input, options = {}) {
        return this.#enqueue(async () => {
            const step = this.#stepFor("predict", options, "predict()");
            const { inputNames } = this.#built;
            const inputs = Array.isArray(input) ? input : [input];
            if (inputs.length !== inputNames.length) {
                throw new RangeError(`predict() needs ${inputNames.length} input tensor(s), but got ${inputs.length}.`);
            }
            const feeds = Object.fromEntries(inputNames.map((name, index) => [name, inputs[index]]));
            let outputs;
            try {
                outputs = await this.#run(step, { feeds, "variables": this.#variables });
            } catch (error) {
                throw describeFeedError(error);
            }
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

    /**
     * What the compiler has to tell about the model on a resource (default: the primary one),
     * over all its steps: a list of { level, code, message, resource, dtype, computeDType,
     * storageDType, ops, layers }, errors first, then warnings, then infos. For example a
     * warning that fp8_e4m3 is calculated in float32 there, or that float64 runs on the host
     * of a GPU. See core/compiler/diagnostics.js for the codes. Errors never appear here: a
     * model with errors is not created, and its CompileError carries them.
     */
    diagnostics(resourceId) {
        if (this.#disposed) {
            throw new Error("This model has been disposed.");
        }
        const resource = resourceId ?? this.#resources[0];
        if (!this.#resources.includes(resource)) {
            throw new Error(`This model does not run on resource "${resource}". Its resources: ${this.#resources.join(", ")}.`);
        }
        return summarize(Object.values(this.#steps).flatMap((step) => step.notes), resource, this.#built.masterVariables);
    }

    /**
     * Frees the model's weights and state, and gives its layers back for use in another
     * model. Safe to call more than once, and after the model's resource was removed.
     * Called from a callback of fit(), it stops the training. The layers are given back at
     * once; the memory is freed when fit() has ended.
     */
    dispose() {
        return this.#enqueue(async () => {
            this.#disposed = true;
            // Safe while fit() still runs: until it stops, it runs steps that were compiled
            // already, and nothing in them uses the layer objects.
            this.#built.release();
            if (this.#running === 0) {
                this.#free();
            }
        }, { "disposing": true });
    }

    [ASYNC_DISPOSE]() {
        return this.dispose();
    }

    #free() {
        if (this.#freed) {
            return;
        }
        this.#freed = true;
        Object.values(this.#steps).forEach((step) => step.dispose());
        this.#variables.dispose();
        this.#variables = null;
    }

    // True if training should stop: the signal was aborted, or the model was disposed.
    #stopped(signal) {
        return Boolean(signal?.aborted) || this.#disposed;
    }

    #requireResource() {
        if (this.#device.alive === false) {
            throw new ResourceLostError(this.#resources[0], "it was removed");
        }
    }

    // Runs a compiled step. Checked before every step, not only when a call starts: the
    // resource can be removed from a callback of fit(), and its memory goes with it.
    // Resolves to the step's results (a step on a GPU runs asynchronously).
    async #run(executable, options) {
        this.#requireResource();
        return executable.run(options);
    }

    // One pass over a dataset: an epoch of training, or an evaluation.
    // Resolves to { losses, metrics } (means over all samples), or null if it was stopped
    // before all its steps had run.
    // The compiled step of evaluate() or predict() for options.weights.
    #stepFor(kind, options, what) {
        const { weights = "declared" } = requireObject(options, `The options of ${what}`);
        if (weights !== "declared" && weights !== "master") {
            throw new TypeError(`${what}: "weights" must be "declared" or "master".`);
        }
        // Without master weights, the masters are the declared weights.
        return weights === "master" && this.#built.master ? this.#steps[`${kind}Master`] : this.#steps[kind];
    }

    async #pass(dataset, epoch, training, signal, onBatchEnd, evaluation = this.#steps.evaluate) {
        const { optimizer, inputNames, targetNames, metricVariables } = this.#built;
        const step = training ? this.#steps.train : evaluation;
        const lossCount = (training ? this.#built.train : this.#built.evaluate).fetches.length;
        if (this.#stopped(signal)) {
            return null;
        }

        // Metrics describe one pass, so every pass counts them in accumulators of its own,
        // which start from zero. Passes can overlap: an evaluation started from a callback of
        // fit() and not awaited goes on while training does.
        const variables = this.#variables.withOwn(metricVariables);

        const sums = new Array(lossCount).fill(0);
        let samples = 0;
        let index = 0;
        const batches = dataset[BATCHES](epoch);
        try {
            for (;;) {
                const { "value": batch, done } = await batches.next();
                if (done) {
                    break;
                }
                // Checked before every step, also the first: a signal that is aborted already
                // must not train. A pass whose steps have all run is complete.
                if (this.#stopped(signal)) {
                    batch.dispose();
                    return null;
                }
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
                        learningRate = new Tensor([optimizer.learningRateAt(this.#step)], [], { "dtype": "float64" });
                        feeds[LEARNING_RATE] = learningRate;
                    }
                    losses = this.#values(await this.#run(step, { feeds, variables }));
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
                        "metrics": await this.#metrics(variables)
                    });
                }
                index++;
                // Give control back to the event loop now and then.
                if (Date.now() - this.#lastPause > 16) {
                    await pause();
                    this.#lastPause = Date.now();
                }
            }
            if (samples === 0) {
                throw new Error("The dataset produced no batches. Add data definitions with dataset.add(), and check \"dropRemainder\".");
            }
            return { "losses": sums.map((sum) => sum / samples), "metrics": await this.#metrics(variables) };
        } finally {
            // The pass's own accumulators: device memory on a GPU.
            variables.dispose();
            await batches.return();
        }
    }

    // The current value of every metric, from the accumulators of a pass.
    async #metrics(variables) {
        if (this.#built.metricResults.length === 0) {
            return [];
        }
        return this.#values(await this.#run(this.#steps.metrics, { variables }));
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

    /**
     * Runs `task` after the calls made before it.
     *
     * While fit() waits for one of its callbacks, calls on the model run at once instead:
     * fit() is waiting for that callback, so a call made from it would never get its turn in
     * the queue. Such a call cannot be told apart from one made elsewhere at that moment, so
     * every call is safe to run in the middle of training, also one that outlives the
     * callback: each pass over a dataset counts its metrics in accumulators of its own, and
     * dispose() only marks the model, which is freed when nothing runs any more.
     */
    #enqueue(task, { disposing = false } = {}) {
        const guarded = async () => {
            if (disposing) {
                return task();
            }
            if (this.#disposed) {
                throw new Error("This model has been disposed.");
            }
            this.#requireResource();
            this.#running++;
            try {
                return await task();
            } finally {
                this.#running--;
                if (this.#disposed && this.#running === 0) {
                    this.#free();
                }
            }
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

// Rewrites the runtime's errors about graph inputs in the model's terms.
function describeFeedError(error) {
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
    requireObject(options, "The options of model.create()");
    const compile = requireObject(options.compile ?? {}, "\"compile\"");
    for (const name of Object.keys(compile)) {
        if (name !== "kernels" && name !== "fusion") {
            throw notYet(`The compile option "${name}"`);
        }
    }
    requireObject(compile.kernels ?? {}, "\"compile.kernels\"");
    let { resources } = options;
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
    const built = buildModel(options);
    try {
        return new Model(built, [...resources], compile);
    } catch (error) {
        // The layers are free again for another attempt.
        built.release();
        throw error;
    }
}

// Loading a saved model: milestone 5.
export async function load() {
    throw notYet("gw.model.load()");
}
