// The Model class, which gw.model.create() and load() resolve to. It runs its methods as calls
// in its call queue (queue.js), which orders them and frees the model once it is disposed; its
// runner (runner.js) holds the compiled steps, the variables and the training counters, and runs
// them. Saving is in save.js, copying weights from a file in load.js.

import { summarize } from "../core/compiler/diagnostics.js";
import { requireDataset, requireObject, requireResourceId, weightsOf } from "./checks.js";
import { MODEL_FILE } from "./file/index.js";
import { loadWeights } from "./load.js";
import { CallQueue } from "./queue.js";
import { Runner } from "./runner.js";
import { writePyTorch } from "./pytorch/index.js";
import { checkExportOptions, savedModel, writeModel } from "./save.js";

const ASYNC_DISPOSE = Symbol.asyncDispose ?? Symbol.for("Symbol.asyncDispose");

export class Model {
    #built;
    #resources;
    // The compiled steps, the variables and the training counters.
    #runner;
    // The order of the calls on the model, and its disposal.
    #queue;

    /**
     * Use gw.model.create() or gw.model.load(). `built` is what model/build makes; a loaded
     * model's also has `initial` (variable name -> values from the file, in the dtype each
     * variable is kept in) and `training` (the counters of a checkpoint, or null).
     */
    constructor(built, resources, compile = {}) {
        if (!built?.graph || !Array.isArray(resources)) {
            throw new TypeError("A model is created with gw.model.create() or gw.model.load().");
        }
        this.#built = built;
        this.#resources = resources;
        const runner = new Runner(built, resources, compile);
        this.#runner = runner;
        this.#queue = new CallQueue({ "check": () => runner.requireResource(), "free": () => runner.dispose() });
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
        return this.#queue.enqueue(async () => {
            if (!this.#built.train && !this.#built.split) {
                throw new Error("This model cannot train: it was loaded without an optimizer, and its file holds none (an optimizer class of your own, or a learning rate given as a function, cannot be saved). Pass one: gw.model.load(source, { optimizer }).");
            }
            const { epochs, validationData, signal } = requireObject(options, "The options of fit()");
            const callbacks = requireObject(options.callbacks ?? {}, "\"callbacks\"");
            if (!Number.isInteger(epochs) || epochs < 1) {
                throw new TypeError("fit() needs \"epochs\": a positive integer.");
            }
            requireDataset(dataset, "fit()");
            if (validationData !== undefined) {
                requireDataset(validationData, "\"validationData\"");
            }
            const stopped = () => this.#stopped(signal);
            const callback = (each, ...args) => this.#queue.callback(each, ...args);

            const history = [];
            for (let epoch = 0; epoch < epochs; epoch++) {
                const train = await this.#runner.pass(dataset, { "training": true, stopped, "onBatchEnd": callbacks.onBatchEnd, callback });
                if (train === null) {
                    break;   // stopped
                }
                this.#runner.countEpoch();
                const logs = {
                    "losses": { "train": train.losses, "val": [] },
                    "metrics": { "train": train.metrics, "val": [] }
                };
                if (validationData) {
                    const validation = await this.#runner.pass(validationData, { stopped });
                    if (validation === null) {
                        break;
                    }
                    logs.losses.val = validation.losses;
                    logs.metrics.val = validation.metrics;
                }
                history.push(logs);
                await this.#queue.callback(callbacks.onEpochEnd, epoch, logs);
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
        return this.#queue.enqueue(async () => {
            requireDataset(dataset, "evaluate()");
            const evaluation = this.#runner.stepFor("evaluate", weightsOf(options, "evaluate()"));
            const result = await this.#runner.pass(dataset, { evaluation, "stopped": () => this.#stopped() });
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
        return this.#queue.enqueue(async () => {
            const step = this.#runner.stepFor("predict", weightsOf(options, "predict()"));
            const { inputNames } = this.#built;
            const inputs = Array.isArray(input) ? input : [input];
            if (inputs.length !== inputNames.length) {
                throw new RangeError(`predict() needs ${inputNames.length} input tensor(s), but got ${inputs.length}.`);
            }
            const outputs = await this.#runner.predict(step, inputs);
            return Array.isArray(input) ? outputs : outputs[0];
        });
    }

    /**
     * Saves the model: calls `callback(chunk, file)` for every chunk of the file, in order, and
     * waits for a callback that returns a Promise. The native format is one file, "model.gw"
     * (see model/file/): the graph that the layers, losses and metrics made, and every weight
     * in its own dtype; a narrow weight with master weights is saved narrow, as every forward
     * pass and evaluate() used it. The backward pass and the optimizer's update are built again
     * when the file is loaded.
     * - options.optimizer: true makes a checkpoint, from which training resumes exactly: it
     *   also holds the masters of narrow weights, the optimizer's state and settings, and the
     *   training counters. Default false.
     * - options.quantize: "int8" or "int4" saves the matrices and kernels (weights of two
     *   dimensions or more in float16, float32 or float64) as integer codes with one scale per
     *   channel of the last axis: a file about 4 or 8 times smaller, whose model calculates with
     *   the values the codes stand for. Biases, normalization parameters and narrow weights are
     *   saved as they are. Not with optimizer: true.
     * - options.format: "gradweaver" (the default), or "pytorch": two files, "model.py", a
     *   PyTorch module whose forward() is the model's inference pass (what predict() computes),
     *   and "model.safetensors", its weights (with quantize, as codes and scales). Not with
     *   optimizer: true.
     */
    export(callback, options = {}) {
        return this.#queue.enqueue(async () => {
            if (typeof callback !== "function") {
                throw new TypeError("export() needs a callback, which is given each chunk and the name of its file.");
            }
            const { format, optimizer, quantize } = checkExportOptions(options);
            if (format === "pytorch") {
                for await (const { file, chunk } of writePyTorch(savedModel(this.#built, this.#runner.variables, false, quantize))) {
                    await callback(chunk, file);
                }
                return;
            }
            for await (const chunk of writeModel(this.#built, this.#runner.variables, this.#runner.counters, optimizer, quantize)) {
                await callback(chunk, MODEL_FILE);
            }
        });
    }

    /**
     * Copies weights from a saved model into this one, matched by variable name ("<layer
     * name>/<variable name>"): the way to reuse trained layers in a new model. Shapes must be
     * equal; dtypes are converted (a narrow weight with a master gets the saved value, or the
     * saved master where the file has one). Optimizer state and metrics are not touched.
     * - options.strict: true (the default) requires every weight of this model to be in the
     *   file and every weight of the file to be in this model; false copies those that match.
     */
    loadWeights(source, options = {}) {
        return this.#queue.enqueue(async () => {
            await loadWeights(this.#built, this.#runner.variables, source, options);
            // On several resources, the others get the weights before the next step.
            this.#runner.weightsChanged();
        });
    }

    /**
     * Shows what the compiler chose for the training step on a resource (default: the primary
     * one), or for the prediction step of a model that cannot train: for every unit of work its
     * op, the layer it comes from, the kernel, and the dtype it is stored and calculated in;
     * and the device memory the step needs, in bytes.
     * The memory is for the batch size of the last training step (1 before any training).
     */
    plan(resourceId) {
        if (this.#queue.disposed) {
            throw new Error("This model has been disposed.");
        }
        requireResourceId(resourceId, "plan", " The memory it shows is for the batch size of the last training step.");
        const resource = resourceId ?? this.#resources[0];
        if (!this.#resources.includes(resource)) {
            throw new Error(`This model does not run on resource "${resource}". Its resources: ${this.#resources.join(", ")}.`);
        }
        return this.#runner.plan(resource);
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
        if (this.#queue.disposed) {
            throw new Error("This model has been disposed.");
        }
        requireResourceId(resourceId, "diagnostics", "");
        const resource = resourceId ?? this.#resources[0];
        if (!this.#resources.includes(resource)) {
            throw new Error(`This model does not run on resource "${resource}". Its resources: ${this.#resources.join(", ")}.`);
        }
        return summarize(this.#runner.notesOf(resource), resource, this.#built.masterVariables);
    }

    /**
     * Frees the model's weights and state, and gives its layers back for use in another
     * model. Safe to call more than once, and after the model's resource was removed.
     * Called from a callback of fit(), it stops the training. The layers are given back at
     * once; the memory is freed when fit() has ended.
     */
    dispose() {
        // Safe while fit() still runs: until it stops, it runs steps that were compiled
        // already, and nothing in them uses the layer objects.
        return this.#queue.dispose(() => this.#built.release());
    }

    [ASYNC_DISPOSE]() {
        return this.dispose();
    }

    // True if training should stop: the signal was aborted, or the model was disposed.
    #stopped(signal) {
        return Boolean(signal?.aborted) || this.#queue.disposed;
    }
}
