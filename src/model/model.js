// The Model class, which gw.model.create() and import() resolve to. It runs its methods as calls
// in its call queue (queue.js), which orders them and frees the model once it is disposed; its
// runner (runner.js) holds the compiled steps, the variables and the training counters, and runs
// them. fit() is in fit.js, saving in save.js, copying weights from a file in import-model.js, reading
// and setting them in weights.js, the summary in summary.js, and generation in generation/.

import { summarize } from "../core/compiler/diagnostics.js";
import { requireDataset, requireResourceId, weightsOf } from "./checks.js";
import { fit } from "./fit.js";
import { Decoder, generateOn } from "./generation/index.js";
import { importWeights } from "./import-model.js";
import { CallQueue } from "./queue.js";
import { Runner } from "./runner.js";
import { exportFiles } from "./save.js";
import { summaryOf } from "./summary.js";
import { getWeights, setWeights } from "./weights.js";

const ASYNC_DISPOSE = Symbol.asyncDispose ?? Symbol.for("Symbol.asyncDispose");

// Not public: resolves once the model can run (its steps on other instances compiled), which
// create() and import() wait for.
export const READY = Symbol("ready");

// Not public: what gw.precision (src/precision/) reads of a model, see [INTERNALS]().
export const INTERNALS = Symbol("internals");

export class Model {
    #built;
    #compile;
    #distribution;
    #runner;
    #queue;

    // Use gw.model.create() or import(). `built` is what model/build makes; a loaded model's has
    // `initial` (variable name -> values from the file, in the dtype each is kept in) and `training`
    // (a checkpoint's counters, or null). `distribution`: distribution/options.js, or null.
    constructor(built, resources, compile = {}, distribution = null) {
        if (!built?.graph || !Array.isArray(resources)) {
            throw new TypeError("A model is created with gw.model.create() or gw.model.import().");
        }
        this.#built = built;
        this.#compile = compile;
        this.#distribution = distribution;
        const runner = new Runner(built, resources, compile, distribution);
        this.#runner = runner;
        this.#queue = new CallQueue({ "check": () => runner.requireResource(), "free": () => runner.dispose() });
    }

    /**
     * Trains the model on a gw.data.Dataset, with the options of FitOptions in
     * src/types/model.d.ts (epochs, validationData, earlyStopping and reduceOnPlateau, monitor.js;
     * signal; callbacks, which fit() awaits). Resolves to a logs entry per finished epoch.
     * Disposing the model from a callback stops training as the signal does.
     */
    fit(dataset, options = {}) {
        return this.#queue.enqueue(async () => {
            if (!this.#built.train && !this.#built.split) {
                throw new Error("This model cannot train: it was loaded without an optimizer, and its file holds none (an optimizer class of your own, or a learning rate given as a function, cannot be saved). Pass one: gw.model.import(source, { optimizer }).");
            }
            return fit(this.#built, this.#runner, dataset, options, { "stopped": (signal) => this.#stopped(signal), "callback": (each, ...args) => this.#queue.callback(each, ...args) });
        });
    }

    /**
     * Measures the model on a dataset. Resolves to { losses, metrics }.
     * - options.weights: "declared" (default): the weights in the dtypes they were declared
     *   in, as every forward pass uses them; "master": the float32 master weights of narrow
     *   variables, unrounded. The difference between the two is what the narrow dtypes cost.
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
        }, { "beside": this.#runner.beside });
    }

    // Writes tokens after a prompt, with a model created with `generation: true` (GenerateOptions).
    generate(prompt, options = {}) {
        return this.#queue.enqueue(() => generateOn(this.#built, this.#runner, prompt, options));
    }

    // The steps of generation, for the caller's own choice of tokens (generation/decoder.js).
    decoder() {
        this.#requireLive();
        return new Decoder(this.#built, this.#runner, this.#queue);
    }

    /**
     * Saves the model: calls `callback(chunk, file)` for every chunk of the file, in order, and
     * waits for a callback that returns a Promise. The native format is one file, "model.gw"
     * (model/file/); ExportOptions in src/types/model.d.ts says what each option does: optimizer
     * (a checkpoint), quantize ("int8", "int4"), format ("gradweaver", "pytorch").
     */
    export(callback, options = {}) {
        return this.#queue.enqueue(async () => {
            if (typeof callback !== "function") {
                throw new TypeError("export() needs a callback, which is given each chunk and the name of its file.");
            }
            for await (const { file, chunk } of exportFiles(this.#built, this.#runner.variables, this.#runner.counters, options)) {
                await callback(chunk, file);
            }
        });
    }

    /**
     * Copies weights from a model file or a safetensors file (with the options `layout` and
     * `names`, see import/) into this one, by variable name: to reuse trained layers (import-model.js).
     * - options.strict: true (the default) requires the same weights in the file and in this
     *   model; false copies those that match.
     */
    importWeights(source, options = {}) {
        return this.#queue.enqueue(async () => {
            try {
                await importWeights(this.#built, this.#runner.variables, source, options);
            } finally {
                // Weights are placed as they are read: a file that fails part of the way through
                // has set those before, which the replicas must have too.
                this.#runner.weightsChanged();
            }
        });
    }

    /**
     * Resolves to copies of the weights that a model file holds, tensors on the host by variable
     * name, which the caller frees. options.names: those to read (default all); options.weights:
     * "declared" (default, as passes use them) or "master" (as kept, which setWeights() takes).
     */
    getWeights(options = {}) {
        return this.#queue.enqueue(() => getWeights(this.#built, this.#runner.variables, options));
    }

    /**
     * Copies the values of tensors into the weights they are named after, converted to the dtype
     * each is kept in. The tensors stay the caller's. Optimizer state is not touched.
     * - options.strict: true requires every weight of the model to be given. Default false.
     */
    setWeights(values, options = {}) {
        return this.#queue.enqueue(async () => {
            await setWeights(this.#built, this.#runner.variables, values, options);
            this.#runner.weightsChanged();
        });
    }

    /** The model's layers, their output shapes and weights; String(summary) is a table. */
    summary() {
        this.#requireLive();
        return summaryOf(this.#built);
    }

    /**
     * Shows what the compiler chose for the training step on a resource (default: the primary
     * one), or for the prediction step of a model that cannot train: for every unit of work its
     * op, layer, kernel and dtypes; and the device memory the step needs, in bytes, for the batch
     * size of the last training step (1 before any training).
     */
    plan(resourceId) {
        this.#requireLive();
        requireResourceId(resourceId, "plan", " The memory it shows is for the batch size of the last training step.");
        return this.#runner.plan(this.#resourceOf(resourceId));
    }

    /**
     * How the model's resources share its work, now: { mode, resources } (see Distribution in
     * src/types/model.d.ts).
     */
    distribution() {
        this.#requireLive();
        return this.#runner.report();
    }

    /**
     * What the compiler has to tell about the model on a resource (default: the primary one),
     * over all its steps, warnings first, then infos (core/compiler/diagnostics.js). Errors never
     * appear here: a model with errors is not created, and its CompileError carries them.
     */
    diagnostics(resourceId) {
        this.#requireLive();
        requireResourceId(resourceId, "diagnostics", "");
        const resource = this.#resourceOf(resourceId);
        return summarize(this.#runner.notesOf(resource), resource, this.#built.masterVariables, this.#built.manyOps);
    }

    /**
     * Frees the model's weights and state, and gives its layers back for use in another model.
     * Safe to call more than once, and after its resource was removed. Called from a callback of
     * fit(), it stops the training: the layers are given back at once, the memory when fit() ends.
     */
    dispose() {
        // Safe while fit() still runs: nothing in its compiled steps uses the layer objects.
        return this.#queue.dispose(() => this.#built.release());
    }

    [ASYNC_DISPOSE]() {
        return this.dispose();
    }

    [READY]() {
        return this.#runner.ready();
    }

    // For gw.precision: the model's parts, and its call queue, to read them while no step runs.
    [INTERNALS]() {
        return { "built": this.#built, "runner": this.#runner, "compile": this.#compile, "distribution": this.#distribution, "queue": this.#queue };
    }

    // The resource that plan() or diagnostics() asks about: by default the primary.
    #resourceOf(resourceId) {
        const { resources } = this.#runner;
        const resource = resourceId ?? resources[0];
        if (!resources.includes(resource)) {
            throw new Error(`This model does not run on resource "${resource}". Its resources: ${resources.join(", ")}.`);
        }
        return resource;
    }

    // Throws once the model is disposed, for the calls that do not wait in its queue.
    #requireLive() {
        if (this.#queue.disposed) {
            throw new Error("This model has been disposed.");
        }
    }

    // True if training should stop: the signal was aborted, or the model was disposed.
    #stopped(signal) {
        return Boolean(signal?.aborted) || this.#queue.disposed;
    }
}
