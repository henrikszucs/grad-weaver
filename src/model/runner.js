// Runs a model's steps. A Runner holds the compiled steps (compile.js), the variables they read
// and update, and the training counters, and runs a step, a prediction, or a pass over a
// dataset (pass.js): an epoch of training, or an evaluation. The Model (model.js) decides what
// runs when.

import { getResource } from "../backend/registry.js";
import { DeviceVariableStore, MemoryVariableStore, VariableStore } from "../core/runtime/variables/index.js";
import { Tensor, VALUES } from "../core/tensor.js";
import { BATCHES } from "../data/dataset.js";
import { ResourceLostError } from "../errors.js";
import { LEARNING_RATE, RANDOM_STEP } from "./build/index.js";
import { compileSteps } from "./compile.js";
import { batchFeeds, describeFeedError } from "./feeds.js";
import { runPass } from "./pass.js";

export class Runner {
    #built;
    // The id of the resource the steps run on, and its device as it was when the model was
    // created.
    #resource;
    #device;
    #variables;
    // The compiled steps: train, evaluate, predict and metrics (see compileSteps()).
    #steps;
    // The batch size of the last training step, for plan().
    #lastBatch = 1;
    // Training steps so far: what a learning-rate schedule is given.
    #step = 0;
    // Training epochs so far, over all calls of fit(): what a shuffled dataset orders by.
    #epoch = 0;

    // Starts the variables from `built.initial` and the counters from `built.training`, if the
    // model was loaded (see the Model's constructor), and compiles the steps on `resource`.
    constructor(built, resource, compile) {
        this.#built = built;
        this.#resource = resource;
        // Planning happens here, so a step that cannot be compiled fails in model.create().
        const { backend, device } = getResource(resource);
        this.#device = device;
        // On a GPU, weights and optimizer state stay in the device's memory between steps; on
        // "wasm", in its WebAssembly memory.
        if (device.hostMemory === false) {
            this.#variables = new DeviceVariableStore(built.graph, device);
        } else {
            this.#variables = device.holdsVariables ? new MemoryVariableStore(built.graph, device) : new VariableStore(built.graph);
        }
        for (const [name, data] of built.initial ?? []) {
            this.#variables.set(name, data);
        }
        // The store has them now; on a GPU it moves them to the device and may let go of them.
        built.initial = null;
        this.#step = built.training?.step ?? 0;
        this.#epoch = built.training?.epoch ?? 0;
        this.#steps = compileSteps(built, { resource, backend, device }, compile);
    }

    // The variable store, for saving and loading weights.
    get variables() {
        return this.#variables;
    }

    // The training counters, which a checkpoint saves.
    get counters() {
        return { "step": this.#step, "epoch": this.#epoch };
    }

    // What the compiler noted about every step (see core/compiler/diagnostics.js).
    get notes() {
        return Object.values(this.#steps).flatMap((step) => step.notes);
    }

    // The plan of the training step, or of the prediction step of a model that cannot train,
    // for the batch size of the last training step.
    plan() {
        return (this.#steps.train ?? this.#steps.predict).plan(this.#lastBatch);
    }

    // Counts an epoch of training whose steps have all run.
    countEpoch() {
        this.#epoch++;
    }

    // Fails once the resource was removed: its memory went with it. Checked before every call
    // on the model (queue.js) and before every step.
    requireResource() {
        if (this.#device.alive === false) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
    }

    // The compiled step of evaluate() or predict() (`kind`) for options.weights.
    stepFor(kind, weights) {
        // Without master weights, the masters are the declared weights.
        return weights === "master" && this.#built.master ? this.#steps[`${kind}Master`] : this.#steps[kind];
    }

    // Runs a prediction step on one tensor per model input. Resolves to one tensor per output.
    async predict(step, inputs) {
        const feeds = Object.fromEntries(this.#built.inputNames.map((name, index) => [name, inputs[index]]));
        try {
            return await this.#run(step, { feeds, "variables": this.#variables });
        } catch (error) {
            throw describeFeedError(error);
        }
    }

    /**
     * One pass over a dataset: an epoch of training, or an evaluation.
     * Resolves to { losses, metrics } (means over all samples), or null if it was stopped
     * before all its steps had run.
     * - training:   true for an epoch of training
     * - evaluation: the compiled step of an evaluation (default: with the declared weights)
     * - stopped():  true if the pass is to stop before its next step
     * - onBatchEnd: a callback of the user's after every batch, which the pass runs as
     *               callback(onBatchEnd, index, logs): through the call queue, so that calls
     *               made from it run at once (see CallQueue.callback())
     */
    async pass(dataset, { training = false, evaluation = this.#steps.evaluate, stopped, onBatchEnd, callback }) {
        const step = training ? this.#steps.train : evaluation;
        if (stopped()) {
            return null;
        }
        // Metrics describe one pass, so every pass counts them in accumulators of its own,
        // which start from zero. Passes can overlap: an evaluation started from a callback of
        // fit() and not awaited goes on while training does.
        const variables = this.#variables.withOwn(this.#built.metricVariables);
        try {
            // The epoch number continues over calls of fit(), so that a shuffled dataset comes
            // in a new order every epoch, not in the same orders for every call.
            return await runPass(dataset[BATCHES](training ? this.#epoch : 0), {
                "lossCount": (training ? this.#built.train : this.#built.evaluate).fetches.length,
                "device": this.#device.hostMemory === false,
                "start": (batch) => this.#start(step, batch, variables, training),
                "metrics": () => this.#metrics(variables),
                stopped,
                onBatchEnd,
                callback
            });
        } finally {
            // The pass's own accumulators: device memory on a GPU.
            variables.dispose();
        }
    }

    // Starts a step on a batch, and takes the batch: { losses, size, failed } for runPass(), the
    // batch freed once the step has run. A training step is counted when it starts, so that the
    // next one, which may start before its losses are read, has the next learning rate and
    // random numbers; a step that fails gives its count back.
    #start(step, batch, variables, training) {
        let learningRate = null;
        const free = () => {
            learningRate?.dispose();
            batch.dispose();
        };
        let running;
        try {
            const feeds = batchFeeds(batch, this.#built.inputNames, this.#built.targetNames);
            if (training) {
                learningRate = new Tensor([this.#built.optimizer.learningRateAt(this.#step)], [], { "dtype": "float64" });
                feeds[LEARNING_RATE] = learningRate;
            }
            running = this.#run(step, { feeds, variables });
        } catch (error) {
            free();
            throw describeFeedError(error);
        }
        if (training) {
            this.#step++;
            this.#lastBatch = batch.size;
        }
        const started = { "size": batch.size, "failed": false };
        started.losses = running.then(valuesOf).catch((error) => {
            started.failed = true;
            if (training) {
                this.#step--;
            }
            throw describeFeedError(error);
        }).finally(free);
        // Handled here as well, so that a step failing while the next one starts is no unhandled
        // rejection: the pass throws its error where it reads its losses.
        started.losses.catch(() => {});
        return started;
    }

    // Frees the compiled steps and the variables. The runner cannot be used afterwards.
    dispose() {
        Object.values(this.#steps).forEach((step) => step.dispose());
        this.#variables.dispose();
        this.#variables = null;
    }

    // The current value of every metric, from the accumulators of a pass.
    async #metrics(variables) {
        if (this.#built.metricResults.length === 0) {
            return [];
        }
        return valuesOf(await this.#run(this.#steps.metrics, { variables }));
    }

    // Runs a compiled step. Checked before every step, not only when a call starts: the
    // resource can be removed from a callback of fit(), and its memory goes with it.
    // Resolves to the step's results (a step on a GPU runs asynchronously).
    async #run(executable, options) {
        this.requireResource();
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
}

// Reads scalar results as numbers and frees their tensors.
function valuesOf(tensors) {
    return tensors.map((tensor) => {
        const value = tensor[VALUES][0];
        tensor.dispose();
        return value;
    });
}
