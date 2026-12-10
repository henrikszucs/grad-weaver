// Runs a model's steps. A Runner holds the model's replicas (replica.js: on each resource, the
// compiled steps and the variables) and the training counters, and runs a step (steps.js), a
// prediction, or a pass over a dataset (pass.js): an epoch of training, or an evaluation. How its
// resources share the work is the `sharing`'s (sharing.js). The Model (model.js) decides what runs
// when.

import { BATCHES } from "../data/dataset.js";
import { meanLosses, valuesOf, weighBatch } from "./feeds.js";
import { AGAIN } from "./distribution/balanced.js";
import { runJobs } from "./distribution/jobs.js";
import { runPass } from "./pass.js";
import { cacheTarget, placeBatch } from "./places.js";
import { dropRemoved } from "./replicas.js";
import { shareAmong } from "./sharing.js";
import { predictOn, startStep } from "./steps.js";

export class Runner {
    #built;
    // One replica per resource, the primary first (replicas.js).
    #replicas;
    // How the replicas share a step: a Single, a Parallel, a Balanced or a Sections.
    #sharing;
    #distribution;
    // - step:      training steps so far: what a learning-rate schedule is given
    // - epoch:     training epochs so far, over all calls of fit(): what a shuffled dataset orders by
    // - rateScale: what the optimizer's learning rate is multiplied by (monitor.js)
    // - lastBatch, learningRate: those of the last training step, for plan() and fit()'s logs
    #counters = { "step": 0, "epoch": 0, "rateScale": 1, "lastBatch": 1, "learningRate": null };
    // Passes over a dataset that are running: replicas are dropped only between them.
    #passes = 0;
    // True while one of them trains: predictions then run on the primary, whose weights count.
    #training = false;

    // Compiles the steps on every resource (the first is the primary) and makes the variables,
    // starting from `built.initial` and the counters from `built.training`, if the model was
    // loaded (see the Model's constructor). `distribution` is the option, checked, or null. A model
    // in sections is divided and compiled by ready().
    constructor(built, resources, compile, distribution = null) {
        this.#built = built;
        this.#distribution = distribution;
        const { replicas, sharing } = shareAmong(built, resources, compile, distribution);
        this.#replicas = replicas;
        this.#sharing = sharing;
        // A model in sections has its variables once it is ready().
        if (!sharing.ready) {
            this.#takeInitial();
        }
        const { step = 0, epoch = 0, rateScale = 1 } = built.training ?? {};
        Object.assign(this.#counters, { step, epoch, rateScale });
    }

    // The variables start from what a file held, once they exist.
    #takeInitial() {
        for (const [name, data] of this.#built.initial ?? []) {
            this.variables.set(name, data);
        }
        // The store has them now; on a GPU it moves them to the device and may let go of them.
        this.#built.initial = null;
    }

    // What a step is started with (steps.js).
    get #parts() {
        return { "built": this.#built, "sharing": this.#sharing, "counters": this.#counters };
    }

    get #primary() {
        return this.#replicas[0];
    }

    // The resources the model runs on, the primary first.
    get resources() {
        return this.#replicas.map((replica) => replica.resource);
    }

    // Resolves once every replica can run: those on other instances have compiled their steps
    // there (rejects with their CompileError), and a model in sections is divided.
    async ready() {
        if (this.#sharing.ready) {
            await this.#sharing.ready();
            this.#takeInitial();
        }
        await Promise.all(this.#replicas.map((replica) => replica.ready?.()));
    }

    // The variable store, for saving and loading weights: the primary's, or of all sections.
    get variables() {
        return this.#sharing.variables ?? this.#primary.variables;
    }

    // Whether predictions may run beside each other: each on a replica of its own.
    get beside() {
        return this.#sharing.jobs !== undefined;
    }

    // What model.distribution() gives: { mode, resources }, per resource what it does.
    report() {
        const mode = this.#distribution?.mode === "sections" ? "sections" : (this.#replicas.length > 1 ? "replicas" : "single");
        const each = this.#sharing.report?.() ?? [{}];
        return { mode, "resources": this.#replicas.map((replica, index) => ({ "resource": replica.resource, ...each[index] })) };
    }

    // The training counters: a checkpoint saves `step`, `epoch` and `rateScale`.
    get counters() {
        return { ...this.#counters };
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
        if (this.#sharing.plan) {
            return this.#sharing.plan(index, this.#counters.lastBatch);
        }
        const name = ["train", "gradients", "predict", "evaluate"].find((step) => replica.has(step));
        return replica.plan(name, Math.max(1, this.#sharing.shareOf?.(index, this.#counters.lastBatch) ?? this.#counters.lastBatch));
    }

    // Counts an epoch of training whose steps have all run.
    countEpoch() {
        this.#counters.epoch++;
    }

    // Multiplies the learning rate of every step from now on by `factor`.
    scaleRate(factor) {
        this.#counters.rateScale *= factor;
    }

    // Fails once a resource was removed or lost: its memory went with it. Checked before every
    // call on the model (queue.js), and by each replica before every step. Another resource than
    // the primary fails only until the application removes it (gw.backend.removeResource()): then
    // the model goes on without it, from the primary's weights, at the next call that is not
    // made while a pass runs. With distribution "replicas" it goes on without asking; in sections
    // every resource holds weights of its own, and none can go.
    requireResource() {
        const { goesOn = false } = this.#sharing;
        if (this.#passes === 0 && this.#sharing.dropped) {
            this.#sharing.dropped(dropRemoved(this.#replicas, { "lost": goesOn }));
        }
        (goesOn ? [this.#primary] : this.#replicas).forEach((replica) => replica.requireResource());
    }

    // The primary's variables changed outside a step (Model.setWeights()): the others get them too.
    weightsChanged() {
        this.#sharing.weightsChanged();
    }

    // The name of the compiled step of evaluate() or predict() (`kind`) for options.weights.
    stepFor(kind, weights) {
        // Without master weights, the masters are the declared weights.
        return weights === "master" && this.#built.master ? `${kind}Master` : kind;
    }

    // Runs a prediction step on one tensor per model input: on the primary, on a replica that is
    // free (balanced.js), or through the sections. Resolves to one tensor per output: on the
    // primary's GPU where every input is there, else on the host (places.js).
    predict(step, inputs) {
        if (this.#sharing.jobs !== undefined && !this.#training) {
            return this.#sharing.predict(step, inputs, (replica) => predictOn(replica, step, inputs, this.#parts));
        }
        return predictOn(this.#sharing.variables ? null : this.#primary, step, inputs, this.#parts);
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
        // On several resources, the training step is split (build/split.js): its gradient step.
        const step = training ? (this.#built.split ? "gradients" : "train") : evaluation;
        if (stopped()) {
            return null;
        }
        const jobs = training ? undefined : this.#sharing.jobs;
        // Metrics describe one pass, so every pass counts them in accumulators of its own,
        // which start from zero, on every resource. Passes can overlap: an evaluation started
        // from a callback of fit() and not awaited goes on while training does.
        const stores = [];
        this.#passes++;
        this.#training ||= training;
        try {
            const { metricVariables } = this.#built;
            stores.push(...this.#sharing.storesOf?.(metricVariables) ?? []);
            (stores.length > 0 ? [] : this.#replicas).forEach((replica) => stores.push(replica.variables.withOwn(metricVariables)));
            // A batch stays on the GPU of a model on one resource; on several, it is split on the
            // host, and a step waits for all of them, and the update, anyway.
            const keeper = this.#sharing.batchesOn;
            // The epoch number continues over calls of fit(), so that a shuffled dataset comes
            // in a new order every epoch, not in the same orders for every call.
            return await (jobs === undefined ? runPass : runJobs)(dataset[BATCHES](training ? this.#counters.epoch : 0, cacheTarget(keeper)), {
                "sumCount": training ? (this.#built.split?.losses ?? this.#built.train.fetches.length) : this.#built.evaluate.fetches.length,
                "width": jobs,
                "ahead": this.#replicas.some((replica) => replica.onDevice),
                "overlap": keeper !== null,
                "means": (sums, samples) => meanLosses(sums, samples, this.#built.lossDivisors),
                "place": async (batch) => weighBatch(await placeBatch(batch, keeper?.device ?? null), this.#built.sampleWeight),
                "start": (batch) => startStep(step, batch, { ...this.#parts, stores, training }),
                "metrics": () => this.#metrics(stores),
                stopped,
                onBatchEnd,
                callback
            });
        } catch (error) {
            if (error !== AGAIN) {
                throw error;
            }
        } finally {
            this.#passes--;
            this.#training &&= !training;
            // The pass's own accumulators (also if a replica could not make its): device memory on a GPU.
            stores.forEach((store) => store.dispose());
        }
        // An evaluation that lost a resource with the metrics it had counted: without it.
        this.requireResource();
        return this.pass(dataset, { training, evaluation, stopped, onBatchEnd, callback });
    }

    // Frees the compiled steps and the variables on every resource, and ends the runner's use.
    dispose() {
        this.#replicas.forEach((replica) => replica.dispose());
    }

    // The value of every metric now, from the accumulators of a pass (`stores`, one per resource).
    async #metrics(stores) {
        if (this.#built.metricResults.length === 0) {
            return [];
        }
        return valuesOf(await this.#sharing.metrics(stores));
    }

    // The replica on a resource.
    #replicaOn(resource) {
        return this.#replicas.find((replica) => replica.resource === resource);
    }
}
