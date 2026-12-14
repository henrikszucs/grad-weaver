// A model on one resource: every step runs on its replica (replica.js) with the whole batch, the
// training step fused (forward pass, gradients and update in one). On another instance, the
// samples it holds there are named by number, not sent (remote/rows.js). The surface of Parallel
// (parallel.js), so that the runner (runner.js) runs a model on one resource and on several alike.

import { Tensor } from "../core/tensor/index.js";
import { BATCH_WEIGHT, LEARNING_RATE } from "./build/index.js";
import { namedSamples } from "./batch-shares.js";
import { batchFeeds, valuesOf } from "./feeds.js";

export class Single {
    #built;
    // The replicas: this one's alone.
    #replicas;

    constructor(built, replicas) {
        this.#built = built;
        this.#replicas = replicas;
    }

    // The replica whose GPU a pass's batches stay on (places.js): this one's, where it is on a
    // device with memory of its own; else null, for the host.
    get batchesOn() {
        const [replica] = this.#replicas;
        return replica.onDevice ? replica : null;
    }

    // The variables changed outside a step (importWeights(), setWeights()): no other resource holds them.
    weightsChanged() {}

    /**
     * A step on a batch: the step `name` with the store of the pass (`stores`, one, for its
     * metrics' accumulators). `step` is the training step count, which the graph's random numbers
     * (Dropout) are drawn for; `learningRate` that of a training step, null for an evaluation;
     * with `apply`, the step "apply" runs after it (gradient accumulation). Of a model with phases,
     * "train" is every phase's step in turn and `learningRate` one rate per phase. Resolves to the step's
     * loss sums. Both steps are started, and the learning rate's tensor made, before this returns.
     */
    step(name, batch, stores, { step, learningRate, apply = false }) {
        const [replica] = this.#replicas;
        const variables = stores[0];
        const feeds = batchFeeds(batch, this.#built);
        const made = [];
        const feed = (input, value) => made.push(feeds[input] = new Tensor([value], [], { "dtype": "float64" }));
        if (learningRate !== null && !Array.isArray(learningRate)) {
            feed(LEARNING_RATE, learningRate);
            if (this.#built.graph.inputs.has(BATCH_WEIGHT)) {
                feed(BATCH_WEIGHT, batch.size);
            }
        }
        const samples = replica.rows === undefined ? undefined : namedSamples(batch, this.#built);
        if (name === "train" && this.#built.phases) {
            return this.#phases(batch, { feeds, variables, samples }, step, learningRate).finally(() => made.forEach((tensor) => tensor.dispose()));
        }
        const losses = replica.run(name, { feeds, variables, samples }, step).then(valuesOf);
        const applied = apply ? replica.run("apply", { "feeds": { [LEARNING_RATE]: feeds[LEARNING_RATE] }, variables }, step) : null;
        return Promise.all([losses, applied]).then(([sums]) => sums).finally(() => made.forEach((tensor) => tensor.dispose()));
    }

    // A training step of a model with phases (build/phases.js): each phase's step in turn on the
    // batch, with its optimizer's learning rate (`rates`, one per phase), the next phase seeing
    // what the one before changed. Resolves to the loss sums of all phases, in the losses' order.
    async #phases(batch, { feeds, variables, samples }, step, rates) {
        const [replica] = this.#replicas;
        const sums = [];
        const runs = this.#built.phases.map((phase, index) => {
            const rate = new Tensor([rates[index]], [], { "dtype": "float64" });
            return replica.run(`train:${index}`, { "feeds": { ...feeds, [LEARNING_RATE]: rate }, variables, samples }, step).then(valuesOf).then((values) => {
                phase.losses.forEach((position, at) => {
                    sums[position] = values[at];
                });
            }).finally(() => rate.dispose());
        });
        await Promise.all(runs);
        return sums;
    }

    // The current value of every metric from the accumulators of a pass (`stores`, one): its
    // results (tensors).
    metrics(stores) {
        const [replica] = this.#replicas;
        return replica.run("metrics", { "variables": stores[0] });
    }
}
