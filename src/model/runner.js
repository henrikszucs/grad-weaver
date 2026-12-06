// Runs a model's steps. A Runner holds the model's replicas (replica.js: on each resource, the
// compiled steps and the variables) and the training counters, and runs a step, a prediction, or a
// pass over a dataset (pass.js): an epoch of training, or an evaluation. On several resources it
// splits each step's batch among them (parallel.js). The Model (model.js) decides what runs when.

import { checkFeeds } from "../core/runtime/step.js";
import { Tensor } from "../core/tensor/index.js";
import { BATCHES } from "../data/dataset.js";
import { LEARNING_RATE } from "./build/index.js";
import { batchFeeds, describeFeedError, valuesOf } from "./feeds.js";
import { Parallel, shareSize } from "./parallel.js";
import { runPass } from "./pass.js";
import { cacheTarget, placeBatch, placeTensors } from "./places.js";
import { dropRemoved, makeReplicas } from "./replicas.js";

export class Runner {
    #built;
    // One replica per resource, the primary first (replicas.js).
    #replicas;
    // How the replicas share a step, on several resources; null on one.
    #parallel = null;
    // The batch size of the last training step, for plan().
    #lastBatch = 1;
    // Passes over a dataset that are running: replicas are dropped only between them.
    #passes = 0;
    // Training steps so far: what a learning-rate schedule is given.
    #step = 0;
    // Training epochs so far, over all calls of fit(): what a shuffled dataset orders by.
    #epoch = 0;

    // Compiles the steps on every resource (the first is the primary) and makes the variables,
    // starting from `built.initial` and the counters from `built.training`, if the model was
    // loaded (see the Model's constructor).
    constructor(built, resources, compile) {
        this.#built = built;
        this.#replicas = makeReplicas(built, resources, compile);
        if (resources.length > 1) {
            // The same array: replicas dropped from it are dropped from the Parallel's.
            this.#parallel = new Parallel(built, this.#replicas);
        }
        // Planning happens above, so a step that cannot be compiled fails in model.create().
        for (const [name, data] of built.initial ?? []) {
            this.#primary.variables.set(name, data);
        }
        // The store has them now; on a GPU it moves them to the device and may let go of them.
        built.initial = null;
        this.#step = built.training?.step ?? 0;
        this.#epoch = built.training?.epoch ?? 0;
    }

    get #primary() {
        return this.#replicas[0];
    }

    // The resources the model runs on, the primary first.
    get resources() {
        return this.#replicas.map((replica) => replica.resource);
    }

    // Resolves once every replica can run: those on other instances have compiled their steps
    // there (rejects with their CompileError).
    async ready() {
        await Promise.all(this.#replicas.map((replica) => replica.ready?.()));
    }

    // The primary's variable store, for saving and loading weights.
    get variables() {
        return this.#primary.variables;
    }

    // The training counters, which a checkpoint saves.
    get counters() {
        return { "step": this.#step, "epoch": this.#epoch };
    }

    // What the compiler noted about the steps on a resource (see core/compiler/diagnostics.js).
    notesOf(resource) {
        return this.#replicaOn(resource).notes;
    }

    /**
     * The plan of the training step on a resource (the gradient step on several), or of its
     * evaluation or prediction step where it has none, for its share of the batch size of the
     * last training step.
     */
    plan(resource) {
        const index = this.#replicas.findIndex((replica) => replica.resource === resource);
        const replica = this.#replicas[index];
        const name = ["train", "gradients", "predict", "evaluate"].find((step) => replica.has(step));
        return replica.plan(name, Math.max(1, shareSize(this.#lastBatch, this.#replicas.length, index)));
    }

    // Counts an epoch of training whose steps have all run.
    countEpoch() {
        this.#epoch++;
    }

    // Fails once a resource was removed or lost: its memory went with it. Checked before every
    // call on the model (queue.js), and by each replica before every step. Another resource than
    // the primary fails only until the application removes it (gw.backend.removeResource()): then
    // the model goes on without it, from the primary's weights, at the next call that is not
    // made while a pass runs.
    requireResource() {
        if (this.#passes === 0) {
            dropRemoved(this.#replicas);
        }
        this.#replicas.forEach((replica) => replica.requireResource());
    }

    // The primary's variables changed outside a step (loadWeights()): the others get them too.
    weightsChanged() {
        this.#parallel?.weightsChanged();
    }

    // The name of the compiled step of evaluate() or predict() (`kind`) for options.weights.
    stepFor(kind, weights) {
        // Without master weights, the masters are the declared weights.
        return weights === "master" && this.#built.master ? `${kind}Master` : kind;
    }

    // Runs a prediction step (on the primary) on one tensor per model input. Resolves to one
    // tensor per output: on the primary's GPU where every input is there, else on the host
    // (places.js).
    async predict(step, inputs) {
        const placed = await placeTensors(inputs, this.#primary);
        const feeds = Object.fromEntries(this.#built.inputNames.map((name, index) => [name, placed.tensors[index]]));
        try {
            return await this.#primary.run(step, { feeds, "variables": this.#primary.variables, "keep": placed.keep }, this.#step);
        } catch (error) {
            throw describeFeedError(error);
        } finally {
            placed.dispose();
        }
    }

    /**
     * One pass over a dataset: an epoch of training, or an evaluation.
     * Resolves to { losses, metrics } (means over all samples), or null if it was stopped
     * before all its steps had run.
     * - training:   true for an epoch of training
     * - evaluation: the name of the step of an evaluation (default: with the declared weights)
     * - stopped():  true if the pass is to stop before its next step
     * - onBatchEnd: a callback of the user's after every batch, which the pass runs as
     *               callback(onBatchEnd, index, logs): through the call queue, so that calls
     *               made from it run at once (see CallQueue.callback())
     */
    async pass(dataset, { training = false, evaluation = "evaluate", stopped, onBatchEnd, callback }) {
        const step = training ? (this.#parallel ? "gradients" : "train") : evaluation;
        if (stopped()) {
            return null;
        }
        // Metrics describe one pass, so every pass counts them in accumulators of its own,
        // which start from zero, on every resource. Passes can overlap: an evaluation started
        // from a callback of fit() and not awaited goes on while training does.
        const stores = [];
        this.#passes++;
        try {
            this.#replicas.forEach((replica) => stores.push(replica.variables.withOwn(this.#built.metricVariables)));
            // The epoch number continues over calls of fit(), so that a shuffled dataset comes
            // in a new order every epoch, not in the same orders for every call.
            return await runPass(dataset[BATCHES](training ? this.#epoch : 0, cacheTarget(this.#parallel === null ? this.#primary : null)), {
                "lossCount": training ? (this.#built.split?.losses ?? this.#built.train.fetches.length) : this.#built.evaluate.fetches.length,
                // On several resources, a step waits for all of them, and the update, anyway.
                "device": this.#parallel === null && this.#primary.onDevice,
                // A batch stays on the GPU of a model on one resource; on several, it is split on the host.
                "place": (batch) => placeBatch(batch, this.#parallel === null && this.#primary.onDevice ? this.#primary.device : null),
                "start": (batch) => this.#start(step, batch, stores, training),
                "metrics": () => this.#metrics(stores),
                stopped,
                onBatchEnd,
                callback
            });
        } finally {
            this.#passes--;
            // The pass's own accumulators (also if a replica could not make its): device memory on a GPU.
            stores.forEach((store) => store.dispose());
        }
    }

    // Starts a step on a batch, and takes the batch: { losses, size, failed } for runPass(), the
    // batch freed once the step has run. A training step is counted when it starts, so that the
    // next one, which may start before its losses are read, has the next learning rate and
    // random numbers; a step that fails gives its count back.
    #start(step, batch, stores, training) {
        let learningRate = null;
        const free = () => {
            learningRate?.dispose();
            batch.dispose();
        };
        let running;
        try {
            const feeds = batchFeeds(batch, this.#built.inputNames, this.#built.targetNames);
            // Data that does not fit fails here, as the step starts, not later when it runs: on a
            // device, a pass starts the next step without waiting for this one, and must not.
            checkFeeds(this.#built.graph, feeds);
            if (this.#parallel) {
                const update = training ? { "step": this.#step, "learningRate": this.#built.optimizer.learningRateAt(this.#step) } : null;
                running = this.#parallel.step(step, batch, stores, update);
            } else {
                if (training) {
                    learningRate = new Tensor([this.#built.optimizer.learningRateAt(this.#step)], [], { "dtype": "float64" });
                    feeds[LEARNING_RATE] = learningRate;
                }
                running = this.#primary.run(step, { feeds, "variables": stores[0] }, this.#step).then(valuesOf);
            }
        } catch (error) {
            free();
            throw describeFeedError(error);
        }
        if (training) {
            this.#step++;
            this.#lastBatch = batch.size;
        }
        const started = { "size": batch.size, "failed": false };
        started.losses = running.catch((error) => {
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

    // Frees the compiled steps and the variables on every resource. The runner cannot be used
    // afterwards.
    dispose() {
        this.#replicas.forEach((replica) => replica.dispose());
    }

    // The current value of every metric, from the accumulators of a pass (`stores`, one per
    // resource).
    async #metrics(stores) {
        if (this.#built.metricResults.length === 0) {
            return [];
        }
        if (this.#parallel) {
            return valuesOf(await this.#parallel.metrics(stores));
        }
        return valuesOf(await this.#primary.run("metrics", { "variables": stores[0] }));
    }

    // The replica on a resource.
    #replicaOn(resource) {
        return this.#replicas.find((replica) => replica.resource === resource);
    }
}
