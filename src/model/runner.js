// Runs a model's steps. A Runner holds the model's replicas (replica.js: on each resource, the
// compiled steps and the variables) and the training counters, and runs a step (steps.js), a
// prediction, or a pass over a dataset (model-pass.js): an epoch of training, or an evaluation.
// How its resources share the work is the `sharing`'s (sharing.js). The Model (model.js) decides
// what runs when.

import { averagedNames, averagedStores, averagedView } from "./averages.js";
import { AGAIN } from "./distribution/balanced.js";
import { passOver } from "./model-pass.js";
import { dropRemoved } from "./replicas.js";
import { shareAmong } from "./sharing.js";
import { Single } from "./single.js";
import { predictOn } from "./steps.js";

export class Runner {
    #built;
    // One replica per resource, the primary first (replicas.js).
    #replicas;
    // How the replicas share a step: a Single, a Parallel, a Balanced or a Sections.
    #sharing;
    #distribution;
    // step and epoch: of training so far (a schedule's step; a shuffled dataset's epoch, over all
    // calls of fit()); rateScale: the learning rate's factor (monitor.js); lastBatch, learningRate:
    // of the last training step, for plan() and fit()'s logs.
    #counters = { "step": 0, "epoch": 0, "rateScale": 1, "lastBatch": 1, "learningRate": null };
    // Passes over a dataset running (replicas are dropped only between them); true while one trains
    // (predictions then run on the primary, whose weights count).
    #passes = 0;
    #training = false;

    // Compiles the steps on every resource (the first is the primary) and makes the variables,
    // starting from `built.initial` (values by name) and `built.training` of a loaded model; an
    // imported one's `built.incoming` (load.js) is read by ready(), once the variables exist.
    // `distribution` is the option, checked, or null. A model in sections is divided and compiled
    // by ready().
    constructor(built, resources, compile, distribution = null) {
        this.#built = built;
        this.#distribution = distribution;
        const { replicas, sharing } = shareAmong(built, resources, compile, distribution);
        this.#replicas = replicas;
        this.#sharing = sharing;
        if (!sharing.ready) {
            this.#takeInitial();
        }
        const { step = 0, epoch = 0, rateScale = 1 } = built.training ?? {};
        Object.assign(this.#counters, { step, epoch, rateScale });
    }

    // The variables start from what a file held.
    #takeInitial() {
        for (const [name, data] of this.#built.initial ?? []) {
            this.variables.set(name, data);
        }
        this.#built.initial = null;
    }

    // What a step is started with (steps.js).
    get #parts() {
        return { "built": this.#built, "sharing": this.#sharing, "counters": this.#counters };
    }

    get #primary() {
        return this.#replicas[0];
    }

    // The resources, the primary first.
    get resources() {
        return this.#replicas.map((replica) => replica.resource);
    }

    // Resolves once every replica can run (those of other instances compiled, else their
    // CompileError), a model in sections is divided, and an imported model's values are in its
    // variables: placed one by one as the file is read, so that on a GPU the host holds one at a
    // time.
    async ready() {
        if (this.#sharing.ready) {
            await this.#sharing.ready();
            this.#takeInitial();
        }
        await Promise.all(this.#replicas.map((replica) => replica.ready?.()));
        const incoming = this.#built.incoming;
        if (incoming) {
            this.#built.incoming = null;
            await incoming((name, data) => this.variables.place(name, data));
        }
    }

    // The variable store, for saving and loading weights: the primary's, or of all sections.
    get variables() {
        return this.#sharing.variables ?? this.#primary.variables;
    }

    // Whether predictions may run beside each other: each on a replica of its own, or one after
    // another on one resource with memory of its own (a GPU), where a prediction's turn ends at its
    // submit, so that the next is sent while the results of the one before come back (the device's
    // turns keep their order; decision 3 of the inference-speed plan).
    get beside() {
        return this.#sharing.jobs !== undefined || (this.#sharing instanceof Single && this.#primary.device?.hostMemory === false);
    }

    // What model.distribution() gives: { mode, resources }, per resource what it does.
    report() {
        const mode = this.#distribution?.mode === "sections" ? "sections" : (this.#replicas.length > 1 ? "replicas" : "single");
        const each = this.#sharing.report?.() ?? [{}];
        const { estimates } = this.#distribution ?? {};
        return { mode, "resources": this.#replicas.map((replica, index) => ({ "resource": replica.resource, ...each[index] })), ...(estimates ? { estimates } : {}) };
    }

    // The training counters: a checkpoint saves `step`, `epoch` and `rateScale`.
    get counters() {
        return { ...this.#counters };
    }

    // What the compiler noted about the steps on a resource (see core/compiler/diagnostics.js).
    notesOf(resource) {
        return this.#replicaOn(resource).notes;
    }

    // What the distribution has to tell about a resource: diagnostics, "resource-idle".
    distributionNotes(resource) {
        return this.#sharing.notesOf?.(this.#replicas.findIndex((replica) => replica.resource === resource)) ?? [];
    }

    // The plan of the training (or gradient) step on a resource, else its prediction or evaluation
    // step, for its share of the batch size of the last training step.
    plan(resource) {
        const index = this.#replicas.findIndex((replica) => replica.resource === resource);
        const replica = this.#replicas[index];
        if (this.#sharing.plan) {
            return this.#sharing.plan(index, this.#counters.lastBatch);
        }
        const name = ["train", "train:0", "gradients", "gradients:0", "predict", "evaluate"].find((step) => replica.has(step));
        return replica.plan(name, Math.max(1, this.#sharing.shareOf?.(index, this.#counters.lastBatch) ?? this.#counters.lastBatch));
    }

    // Counts an epoch whose steps have all run.
    countEpoch() {
        this.#counters.epoch++;
    }

    // Multiplies the learning rate of every step from now on by `factor`.
    scaleRate(factor) {
        this.#counters.rateScale *= factor;
    }

    // Fails once a resource was removed or lost (before every call, queue.js, and step). Another
    // than the primary fails until the application removes it (gw.backend.removeResource()); then
    // the model goes on without it at the next call outside a pass. With "replicas" it goes on
    // without asking; in sections every resource holds weights of its own, and none can go.
    requireResource() {
        // A primary that moved and was lost: the first one takes over (distribution/balanced.js).
        this.#sharing.recover?.();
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

    // The step of evaluate() or predict() (`kind`) for options.weights (without masters, the
    // declared weights are the masters).
    stepFor(kind, weights) {
        return weights === "master" && this.#built.master ? `${kind}Master` : kind;
    }

    // The view of the model's store that getWeights() and export() read the weights' averages through.
    viewFor(what) {
        return averagedView(this.#built, this.variables, what);
    }

    // What options.weights "average" reads (averages.js), or null: another choice, or no update yet.
    async averagedFor(weights, what) {
        const names = weights === "average" ? await averagedNames(this.#built, this.variables, what) : null;
        return names?.size > 0 ? names : null;
    }

    // The stores a prediction or generation reads the averages `names` through: the primary's, or the sections'.
    averagedStores(names) {
        return averagedStores({ "built": this.#built, "replicas": this.#replicas, "sharing": this.#sharing }, names, { "all": Boolean(this.#sharing.variables) });
    }

    // Runs a prediction on one tensor per model input: on the primary, a free replica (balanced.js)
    // or the sections. Resolves to one tensor per output: on the primary's GPU where every input
    // is there, else on the host (places.js). With `averaged` (averagedFor()), with the averages.
    async predict(step, inputs, averaged = null) {
        if (averaged !== null) {
            const read = await this.averagedStores(averaged);
            const options = this.#sharing.variables ? { "stores": read.stores } : { "variables": read.stores[0] };
            return predictOn(this.#sharing.variables ? null : this.#primary, step, inputs, { ...this.#parts, ...options }).finally(() => read.dispose());
        }
        if (this.#sharing.jobs !== undefined && !this.#training) {
            return this.#sharing.predict(step, inputs, (replica) => predictOn(replica, step, inputs, this.#parts));
        }
        return predictOn(this.#sharing.variables ? null : this.#primary, step, inputs, this.#parts);
    }

    // Runs a step of generation (model/generation/) on the primary, its results kept on its GPU;
    // of a model in sections, stage by stage on them. `stores`: averagedStores()'s, or null.
    decodeStep(name, feeds, stores = null) {
        if (this.#sharing.decode) {
            return this.#sharing.decode(name, feeds, stores);
        }
        const primary = this.#primary;
        return primary.run(name, { feeds, "variables": stores?.[0] ?? primary.variables, "keep": primary.onDevice }, this.#counters.step);
    }

    /**
     * One pass over a dataset: an epoch of training, or an evaluation (model-pass.js, with its
     * options). Resolves to { losses, metrics } (means over all samples), or null if it was
     * stopped before all its steps had run. An evaluation that lost a resource with the metrics
     * it had counted starts again without it.
     */
    async pass(dataset, options) {
        const result = await passOver({
            "built": this.#built,
            "sharing": this.#sharing,
            "replicas": this.#replicas,
            "counters": this.#counters,
            "parts": this.#parts,
            "enter": (training) => {
                this.#passes++;
                this.#training ||= training;
            },
            "leave": (training) => {
                this.#passes--;
                this.#training &&= !training;
            }
        }, dataset, options);
        if (result !== AGAIN) {
            return result;
        }
        this.requireResource();
        return this.pass(dataset, options);
    }

    // Frees the steps and the variables on every resource.
    dispose() {
        this.#replicas.forEach((replica) => replica.dispose());
    }

    // The replica on a resource.
    #replicaOn(resource) {
        return this.#replicas.find((replica) => replica.resource === resource);
    }
}
