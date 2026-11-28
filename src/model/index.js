// Public gw.model: creating and running models.

import { defaultResource, getResource } from "../backend/registry.js";
import { summarize } from "../core/compiler/diagnostics.js";
import { castValues, valuesFrom } from "../core/dtype.js";
import { formatShape, sameShape } from "../core/graph/shape.js";
import { Executable } from "../core/runtime/executable.js";
import { DeviceVariableStore, VariableStore } from "../core/runtime/variables.js";
import { Tensor, VALUES } from "../core/tensor.js";
import { BATCHES, Dataset } from "../data/dataset.js";
import { CompileError, notImplemented as notYet, ResourceLostError } from "../errors.js";
import { optimizerFromSettings, optimizerSettings } from "../optimizers/index.js";
import { VERSION } from "../version.js";
import { buildModel, checkLoadOptions, LEARNING_RATE, RANDOM_STEP, rebuildModel, saveParts } from "./build.js";
import { MODEL_FILE, openModelFile, writeModelFile } from "./file.js";
import { QUANTIZED_DTYPES, quantizableWeights, quantizedNames, quantizeGraph, quantizeValues } from "./quantize.js";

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

    /**
     * Use gw.model.create() or gw.model.load(). `built` is what model/build.js makes; a loaded
     * model's also has `initial` (variable name -> values from the file, in the dtype each
     * variable is kept in) and `training` (the counters of a checkpoint, or null).
     */
    constructor(built, resources, compile = {}) {
        if (!built?.graph || !Array.isArray(resources)) {
            throw new TypeError("A model is created with gw.model.create() or gw.model.load().");
        }
        this.#built = built;
        this.#resources = resources;
        // Planning happens here, so a step that cannot be compiled fails in model.create().
        const { backend, device } = getResource(resources[0]);
        this.#device = device;
        // On a GPU, weights and optimizer state stay in the device's memory between steps.
        this.#variables = device.hostMemory === false ? new DeviceVariableStore(built.graph, device) : new VariableStore(built.graph);
        for (const [name, data] of built.initial ?? []) {
            this.#variables.set(name, data);
        }
        // The store has them now; on a GPU it moves them to the device and may let go of them.
        built.initial = null;
        this.#step = built.training?.step ?? 0;
        this.#epoch = built.training?.epoch ?? 0;
        const options = {
            backend,
            device,
            "kernels": compile.kernels ?? {},
            "fusion": compile.fusion ?? true,
            "rewrites": compile.rewrites ?? true,
            "fallback": fallbackOf(compile.fallback, resources[0]),
            "resource": resources[0]
        };
        const { graph } = built;
        // A model without an optimizer (loaded from a file that holds none) has no training step.
        const steps = { "evaluate": built.evaluate, "predict": built.predict, "metrics": { "fetches": built.metricResults } };
        if (built.train) {
            steps.train = built.train;
        }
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
            if (!this.#steps.train) {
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

    /**
     * Saves the model: calls `callback(chunk, file)` for every chunk of the file, in order, and
     * waits for a callback that returns a Promise. The native format is one file, "model.gw"
     * (see model/file.js): the graph that the layers, losses and metrics made, and every weight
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
     * - options.format: "gradweaver" (the default); "pytorch" is not implemented yet.
     */
    export(callback, options = {}) {
        return this.#enqueue(async () => {
            if (typeof callback !== "function") {
                throw new TypeError("export() needs a callback, which is given each chunk and the name of its file.");
            }
            const { format = "gradweaver", optimizer = false, quantize = null } = requireObject(options, "The options of export()");
            if (format === "pytorch") {
                throw notYet("Exporting to PyTorch");
            }
            if (format !== "gradweaver") {
                throw new TypeError("export(): \"format\" must be \"gradweaver\" or \"pytorch\".");
            }
            if (typeof optimizer !== "boolean") {
                throw new TypeError("export(): \"optimizer\" must be true or false.");
            }
            if (quantize !== null && !QUANTIZED_DTYPES.includes(quantize)) {
                throw new TypeError(`export(): "quantize" must be ${QUANTIZED_DTYPES.map((dtype) => `"${dtype}"`).join(" or ")}.`);
            }
            if (quantize !== null && optimizer) {
                throw new TypeError("export(): a checkpoint (optimizer: true) cannot be quantized: training resumes from the exact weights.");
            }
            for await (const chunk of this.#write(optimizer, quantize)) {
                await callback(chunk, MODEL_FILE);
            }
        });
    }

    // The chunks of the model's file (see export()).
    #write(checkpoint, quantize) {
        const built = this.#built;
        let { graph, model } = saveParts(built);
        const quantized = quantize === null ? new Set() : quantizableWeights(graph);
        const store = this.#variables;
        const current = (name) => (typeof store.hostData === "function" ? store.hostData(name) : store.get(name).data);
        const metricVariables = new Set(built.metricVariables);
        const saved = new Set(graph.variables.map(({ name }) => name));
        const entries = [];
        for (const name of saved) {
            const variable = built.graph.getVariable(name);
            if (quantized.has(name)) {
                // Computed when the codes are written, and kept for the scale that follows.
                let both = null;
                const parts = () => (both ??= (async () => quantizeValues(await current(name), variable.shape, variable.dtype, quantize))());
                const { codes, scale } = quantizedNames(name);
                entries.push(
                    { "name": codes, "role": "weight", "dtype": quantize, "shape": variable.shape, "values": async () => (await parts()).codes },
                    { "name": scale, "role": "weight", "dtype": variable.dtype, "shape": [variable.shape.at(-1)], "values": async () => (await parts()).scale }
                );
            } else if (!metricVariables.has(name)) {
                // In its own dtype: a master is rounded, as every read in a layer rounds it.
                const values = async () => (variable.masterDType === variable.dtype ? current(name) : castValues(await current(name), variable.dtype));
                entries.push({ name, "role": "weight", "dtype": variable.dtype, "shape": variable.shape, values });
            }
        }
        if (checkpoint) {
            for (const name of saved) {
                const variable = built.graph.getVariable(name);
                if (variable.masterDType !== variable.dtype) {
                    entries.push({ name, "role": "master", "dtype": variable.masterDType, "shape": variable.shape, "values": () => current(name) });
                }
            }
            // The optimizer's state: the variables it declared, which the file's graph does not hold.
            for (const variable of built.graph.variables.values()) {
                if (!saved.has(variable.name)) {
                    entries.push({ "name": variable.name, "role": "optimizer", "dtype": variable.masterDType, "shape": variable.shape, "values": () => current(variable.name) });
                }
            }
        }
        if (quantized.size > 0) {
            ({ graph, model } = quantizeGraph({ graph, model }, quantized, quantize));
        }
        const header = {
            "library": "gradweaver",
            "version": VERSION,
            graph,
            model,
            "optimizer": built.optimizer ? optimizerSettings(built.optimizer) : null,
            ...(checkpoint ? { "training": { "step": this.#step, "epoch": this.#epoch } } : {})
        };
        return writeModelFile(header, entries);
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
        return this.#enqueue(async () => {
            const { strict = true } = requireObject(options, "The options of loadWeights()");
            if (typeof strict !== "boolean") {
                throw new TypeError("loadWeights(): \"strict\" must be true or false.");
            }
            const file = await openModelFile(source);
            try {
                const entries = new Map(file.header.variables.map((entry) => [`${entry.role}:${entry.name}`, entry]));
                const metricVariables = new Set(this.#built.metricVariables);
                const own = saveParts(this.#built).graph.variables
                    .filter(({ name }) => !metricVariables.has(name))
                    .map(({ name }) => this.#built.graph.getVariable(name));
                const ownNames = new Set(own.map((variable) => variable.name));
                const missing = own.filter((variable) => !entries.has(`weight:${variable.name}`)).map((variable) => variable.name);
                const extra = file.header.variables.filter((entry) => entry.role === "weight" && !ownNames.has(entry.name)).map((entry) => entry.name);
                if (strict && (missing.length > 0 || extra.length > 0)) {
                    const lists = [missing.length > 0 ? ` Not in the file: ${missing.join(", ")}.` : "", extra.length > 0 ? ` Not in this model: ${extra.join(", ")}.` : ""].join("");
                    throw new Error(`loadWeights(): the weights of the file and of this model differ.${lists} Pass { strict: false } to copy those that match.`);
                }
                const matched = own.filter((variable) => entries.has(`weight:${variable.name}`));
                for (const variable of matched) {
                    const { shape } = entries.get(`weight:${variable.name}`);
                    if (!sameShape(shape, variable.shape)) {
                        throw new RangeError(`loadWeights(): variable "${variable.name}" has shape ${formatShape(shape)} in the file, but ${formatShape(variable.shape)} in this model.`);
                    }
                }
                const values = await file.read();
                for (const variable of matched) {
                    const master = entries.get(`master:${variable.name}`);
                    const saved = master?.dtype === variable.masterDType ? values.get(`master:${variable.name}`) : values.get(`weight:${variable.name}`);
                    this.#variables.set(variable.name, valuesFrom(saved, variable.masterDType));
                }
            } catch (error) {
                file.close();
                throw error;
            }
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
        if (this.#disposed) {
            throw new Error("This model has been disposed.");
        }
        requireResourceId(resourceId, "plan", " The memory it shows is for the batch size of the last training step.");
        if (resourceId !== undefined && !this.#resources.includes(resourceId)) {
            throw new Error(`This model does not run on resource "${resourceId}". Its resources: ${this.#resources.join(", ")}.`);
        }
        return (this.#steps.train ?? this.#steps.predict).plan(this.#lastBatch);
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
        requireResourceId(resourceId, "diagnostics", "");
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
        if (options.feeds === undefined || !this.#built.graph.inputs.has(RANDOM_STEP)) {
            return executable.run(options);
        }
        // Random numbers (Dropout) are drawn for the number of training steps so far: each
        // training step draws new ones, and a model resumed from a checkpoint draws what it
        // would have drawn.
        const step = new Tensor([this.#step % 2 ** 32], [], { "dtype": "uint32" });
        try {
            return await executable.run({ ...options, "feeds": { ...options.feeds, [RANDOM_STEP]: step } });
        } finally {
            step.dispose();
        }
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

// plan() and diagnostics() take the id of a resource or nothing; an options object would
// otherwise end in a message about the resource "[object Object]".
function requireResourceId(resourceId, method, note) {
    if (resourceId !== undefined && typeof resourceId !== "string") {
        const given = resourceId === null ? "null" : `${typeof resourceId === "object" ? "an" : "a"} ${typeof resourceId}`;
        throw new TypeError(`${method}() takes the id of a resource (a string) or nothing, not ${given}.${note}`);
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
    const compile = checkCompile(options.compile);
    const resources = await resourcesOf(options.resources, "model.create()");
    const built = buildModel(options);
    try {
        return new Model(built, resources, compile);
    } catch (error) {
        // The layers are free again for another attempt.
        built.release();
        throw error;
    }
}

// The compile options of create() and load().
function checkCompile(given) {
    const compile = requireObject(given ?? {}, "\"compile\"");
    for (const name of Object.keys(compile)) {
        if (!["kernels", "fusion", "rewrites", "fallback"].includes(name)) {
            throw notYet(`The compile option "${name}"`);
        }
    }
    requireObject(compile.kernels ?? {}, "\"compile.kernels\"");
    for (const name of ["fusion", "rewrites"]) {
        if (compile[name] !== undefined && typeof compile[name] !== "boolean") {
            throw new TypeError(`"compile.${name}" must be true or false.`);
        }
    }
    const { fallback = "error" } = compile;
    if (fallback !== "error" && !(typeof fallback === "string" && fallback.startsWith("resource:"))) {
        throw new TypeError("\"compile.fallback\" must be \"error\" or \"resource:<id>\", with the id of a resource.");
    }
    return compile;
}

/**
 * The resource that work runs on when the model's backend has no kernel for an op (see "When a
 * backend lacks a kernel" in docs/plans/core-architecture.md): null for "error", the default,
 * which makes such a model fail to compile with the ops named. A backend whose device has memory
 * of its own (a GPU) can hand such work to the host's "js" kernels, so the resource named must
 * be a "js" one. A "js" model needs no fallback: every op has a "js" kernel.
 */
function fallbackOf(fallback = "error", resource) {
    if (fallback === "error") {
        return null;
    }
    const id = fallback.slice("resource:".length);
    const target = getResource(id);
    if (target.backend !== "js") {
        throw notYet(`Falling back to a resource of backend "${target.backend}"`);
    }
    return getResource(resource).device.hostMemory === false ? id : null;
}

// The resources of create() and load(): checked, or a "js" resource if none are given.
async function resourcesOf(given, what) {
    const resources = given === undefined ? [await defaultResource()] : given;
    if (!Array.isArray(resources) || resources.length === 0) {
        throw new TypeError(`${what}: "resources" must be a non-empty array of resource ids.`);
    }
    resources.forEach((id) => getResource(id));
    if (resources.length > 1) {
        throw notYet("Training on several resources");
    }
    return [...resources];
}

/**
 * Loads a model saved with Model.export(), from a Uint8Array, a ReadableStream or an async
 * iterable of Uint8Arrays (a Node file stream is one). The file holds the graph that the layers,
 * losses and metrics made; the backward pass and the optimizer's update are built again, so the
 * loaded model trains as the saved one did. It needs none of the layer classes: a model of
 * custom layers loads without them.
 * - losses, lossWeights, metrics: replace the saved ones (new loss weights default to 1)
 * - optimizer: replaces the saved one. Needed to train a model whose optimizer could not be
 *              saved: a class of your own, or a learning rate given as a function. Without
 *              one, such a model predicts and evaluates but does not train.
 * - resources, compile: as for create()
 * A checkpoint (export with { optimizer: true }) resumes where it stopped: its masters,
 * optimizer state and training counters come back too. The file is checked before anything
 * is allocated for it.
 */
export async function load(source, options = {}) {
    requireObject(options, "The options of model.load()");
    const compile = checkCompile(options.compile);
    const file = await openModelFile(source);
    let built;
    try {
        const { header } = file;
        const outputs = header.model?.outputs?.training;
        if (!Array.isArray(outputs)) {
            throw new TypeError("The model file is damaged: it does not say what the model's outputs are.");
        }
        const training = checkLoadOptions(options, outputs.length);
        built = rebuildModel(header, { ...training, "optimizer": training.optimizer ?? optimizerFromSettings(header.optimizer) });
        const kept = checkSavedVariables(header.variables, built);
        const values = await file.read();
        built.initial = new Map();
        for (const { name, role } of header.variables) {
            const variable = kept.get(`${role}:${name}`);
            if (variable) {
                // A master replaces the weight it was saved with; it comes later in the file.
                built.initial.set(name, valuesFrom(values.get(`${role}:${name}`), variable.masterDType));
            }
        }
        built.training = header.training ?? null;
    } catch (error) {
        file.close();
        throw error;
    }
    return new Model(built, await resourcesOf(options.resources, "model.load()"), compile);
}

/**
 * Checks that the variables a file holds values for are those of the graph built from it:
 * every weight is there, with its shape and dtype. Returns `${role}:${name}` -> variable for the
 * values to use. Optimizer state is used where a variable of that name, shape and dtype exists
 * (the same optimizer); another optimizer starts afresh.
 */
function checkSavedVariables(entries, built) {
    const kept = new Map();
    const damaged = (what) => new TypeError(`The model file is damaged: ${what}.`);
    const metricVariables = new Set(built.metricVariables);
    // The variables of the saved part of the graph; the others are the optimizer's.
    const savedNames = new Set(saveParts(built).graph.variables.map(({ name }) => name));
    for (const { name, role, dtype, shape } of entries) {
        const variable = built.graph.variables.get(name);
        const fits = variable !== undefined && sameShape(variable.shape, shape);
        if (role === "weight") {
            if (!fits || variable.dtype !== dtype) {
                throw damaged(`it has values for variable "${name}", which its graph does not have in that shape and dtype`);
            }
            kept.set(`${role}:${name}`, variable);
        } else if (role === "master") {
            if (!fits || variable.masterDType !== dtype) {
                throw damaged(`it has a master for variable "${name}", which its graph does not keep in that shape and dtype`);
            }
            kept.set(`${role}:${name}`, variable);
        } else if (fits && variable.masterDType === dtype && !savedNames.has(name)) {
            kept.set(`${role}:${name}`, variable);
        }
    }
    for (const name of savedNames) {
        if (!metricVariables.has(name) && !kept.has(`weight:${name}`)) {
            throw damaged(`it has no values for variable "${name}"`);
        }
    }
    return kept;
}
