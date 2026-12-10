// A model on one resource: every step runs on its replica (replica.js) with the whole batch, the
// training step fused (forward pass, gradients and update in one). The surface of Parallel
// (parallel.js), so that the runner (runner.js) runs a model on one resource and on several alike.

import { Tensor } from "../core/tensor/index.js";
import { LEARNING_RATE } from "./build/index.js";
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

    // The variables changed outside a step (loadWeights()): no other resource holds them.
    weightsChanged() {}

    /**
     * A step on a batch: the step `name` with the store of the pass (`stores`, one, for its
     * metrics' accumulators). `step` is the training step count, which the graph's random numbers
     * (Dropout) are drawn for; `learningRate` that of a training step, null for an evaluation.
     * Resolves to the step's loss sums. The learning rate's tensor is made before this returns.
     */
    step(name, batch, stores, { step, learningRate }) {
        const [replica] = this.#replicas;
        const feeds = batchFeeds(batch, this.#built.inputNames, this.#built.targetNames);
        const rate = learningRate === null ? null : new Tensor([learningRate], [], { "dtype": "float64" });
        if (rate !== null) {
            feeds[LEARNING_RATE] = rate;
        }
        return replica.run(name, { feeds, "variables": stores[0] }, step).then(valuesOf).finally(() => rate?.dispose());
    }

    // The current value of every metric from the accumulators of a pass (`stores`, one): its
    // results (tensors).
    metrics(stores) {
        const [replica] = this.#replicas;
        return replica.run("metrics", { "variables": stores[0] });
    }
}
