// Data parallelism: a model on several resources (see "Multiple resources" in
// docs/plans/2026-11-27-core-architecture.md). Each batch is split into shares, one per resource,
// as equal as can be (the samples left over go to the first ones). In a training step every
// resource runs the gradient step (model/build/split.js) on its share, at the same time where it
// can (a GPU's step runs while the host computes another); the gradients are averaged on the host,
// weighted by the shares' sizes, in float64; the primary (the first resource) runs the update with
// them, and gives the others the variables that changed. Only the primary updates weights, so all
// resources hold the same ones, although their arithmetic differs. Evaluations split their batches
// the same way; each resource counts its share's metrics in accumulators of its own, which are
// added up on the primary. The losses of a step are sums over its samples, so the shares' add up.

import { getDType } from "../core/dtype/index.js";
import { Tensor, VALUES } from "../core/tensor.js";
import { LEARNING_RATE } from "./build/index.js";
import { batchFeeds } from "./feeds.js";

// Rows [start, start + size) of a tensor along its first axis, as a new tensor.
function rows(tensor, start, size) {
    const values = tensor[VALUES];
    const row = values.length / tensor.shape[0];
    return new Tensor(values.slice(start * row, (start + size) * row), [size, ...tensor.shape.slice(1)], { "dtype": tensor.dtype });
}

/**
 * Splits a batch ({ size, x, y }) into `count` shares along the batch dimension: [{ index, size,
 * x, y }], as equal as can be, the samples left over to the first shares; a share of no samples is
 * left out. The tensors are new, for the caller to free.
 */
export function splitBatch(batch, count) {
    const base = Math.floor(batch.size / count);
    const shares = [];
    let start = 0;
    for (let index = 0; index < count; index++) {
        const size = base + (index < batch.size % count ? 1 : 0);
        if (size > 0) {
            shares.push({ index, size, "x": batch.x.map((tensor) => rows(tensor, start, size)), "y": batch.y.map((tensor) => rows(tensor, start, size)) });
        }
        start += size;
    }
    return shares;
}

/**
 * The mean of the shares' values (tensors of one shape and dtype), weighted by their sizes, in
 * float64, rounded to the dtype once. Values that are not floats (a count, say) cannot be
 * averaged: the first share's, the primary's, are taken.
 */
export function weightedMean(tensors, sizes) {
    const [first] = tensors;
    if (getDType(first.dtype).kind !== "float") {
        return new Tensor(first[VALUES].slice(), [...first.shape], { "dtype": first.dtype });
    }
    const total = sizes.reduce((sum, size) => sum + size, 0);
    const sums = new Float64Array(first[VALUES].length);
    tensors.forEach((tensor, position) => {
        const values = tensor[VALUES];
        for (let i = 0; i < sums.length; i++) {
            sums[i] += sizes[position] * values[i];
        }
    });
    for (let i = 0; i < sums.length; i++) {
        sums[i] /= total;
    }
    return new Tensor(sums, [...first.shape], { "dtype": first.dtype });
}

// Waits for every promise, then throws the first failure, so that nothing runs on after it.
async function settle(promises) {
    const outcomes = await Promise.allSettled(promises);
    const failed = outcomes.find((outcome) => outcome.status === "rejected");
    if (failed) {
        throw failed.reason;
    }
}

export class Parallel {
    #built;
    // The replicas (replica.js), the primary first.
    #replicas;
    // False until the others hold the primary's values of every variable they read: at the
    // start, and after loadWeights().
    #synced = false;

    constructor(built, replicas) {
        this.#built = built;
        this.#replicas = replicas;
    }

    // The primary's variables changed outside a step (loadWeights()): the others get them before
    // the next step.
    weightsChanged() {
        this.#synced = false;
    }

    /**
     * A step on a batch, split into shares: the step `name` (the gradient step, or an
     * evaluation) on every replica, with its store of the pass (`stores`, one per replica, for
     * its metrics' accumulators). A training step (`update`: { step, learningRate }) then runs the
     * update on the primary and gives the others the variables that changed. Resolves to the
     * step's loss sums.
     */
    async step(name, batch, stores, update = null) {
        if (!this.#synced) {
            await this.#broadcast(this.#built.split?.replicated ?? this.#readByAll());
            this.#synced = true;
        }
        const shares = splitBatch(batch, this.#replicas.length);
        const results = new Array(shares.length).fill(null);
        try {
            // Steps on a device with memory of its own start first, and compute while the host
            // runs the others. Each share draws random numbers of its own (Dropout).
            const order = [...shares.keys()].sort((a, b) => Number(this.#replicaOf(shares[b]).onDevice) - Number(this.#replicaOf(shares[a]).onDevice));
            const count = this.#replicas.length;
            await settle(order.map((position) => {
                const share = shares[position];
                const feeds = batchFeeds(share, this.#built.inputNames, this.#built.targetNames);
                const randomStep = update ? update.step * count + share.index : 0;
                return this.#replicaOf(share).run(name, { feeds, "variables": stores[share.index] }, randomStep).then((fetched) => {
                    results[position] = fetched;
                });
            }));
            const losses = this.#lossCount(name, results[0]);
            const sums = new Array(losses).fill(0);
            for (const fetched of results) {
                for (let position = 0; position < losses; position++) {
                    sums[position] += fetched[position][VALUES][0];
                }
            }
            if (update) {
                await this.#update(shares.map((share) => share.size), results, update);
            }
            return sums;
        } finally {
            results.forEach((fetched) => fetched?.forEach((tensor) => tensor.dispose()));
            shares.forEach((share) => [...share.x, ...share.y].forEach((tensor) => tensor.dispose()));
        }
    }

    /**
     * The current value of every metric from the replicas' accumulators of a pass (`stores`):
     * added up on the primary, which computes the results. Resolves to its results (tensors).
     */
    async metrics(stores) {
        const [primary] = this.#replicas;
        const merged = primary.variables.withOwn(this.#built.metricVariables);
        try {
            for (const name of this.#built.metricVariables) {
                const parts = await Promise.all(this.#replicas.map((replica, index) => this.#read(replica, stores[index], name)));
                const sum = new parts[0].constructor(parts[0].length);
                for (const part of parts) {
                    part.forEach((value, i) => {
                        sum[i] += value;
                    });
                }
                merged.set(name, sum);
            }
            return await primary.run("metrics", { "variables": merged });
        } finally {
            merged.dispose();
        }
    }

    #replicaOf(share) {
        return this.#replicas[share.index];
    }

    // How many of a step's fetches are its loss sums.
    #lossCount(name, fetched) {
        return name === "gradients" ? this.#built.split.losses : fetched.length;
    }

    // The update on the primary, with the shares' gradients and assigned values averaged, then
    // the others given the variables that changed.
    async #update(sizes, results, { step, learningRate }) {
        const { trained, assigned, losses } = this.#built.split;
        const feeds = {};
        [...trained, ...assigned].forEach(({ input }, position) => {
            feeds[input] = weightedMean(results.map((fetched) => fetched[losses + position]), sizes);
        });
        feeds[LEARNING_RATE] = new Tensor([learningRate], [], { "dtype": "float64" });
        const [primary] = this.#replicas;
        try {
            await primary.run("update", { feeds, "variables": primary.variables }, step);
        } finally {
            Object.values(feeds).forEach((tensor) => tensor.dispose());
        }
        const replicated = new Set(this.#built.split.replicated);
        await this.#broadcast([...trained, ...assigned].map(({ variable }) => variable).filter((name) => replicated.has(name)));
    }

    // Gives every replica but the primary the primary's values of the variables `names`.
    async #broadcast(names) {
        const [primary, ...others] = this.#replicas;
        for (const name of names) {
            const values = await this.#read(primary, primary.variables, name);
            for (const replica of others) {
                replica.variables.set(name, values.slice());
            }
        }
    }

    // A variable's values in a replica's store (one of its stores of a pass), as a copy: a GPU's
    // read from the device.
    async #read(replica, store, name) {
        return replica.onDevice ? (await store.hostData(name)).slice() : store.get(name).data.slice();
    }

    // The variables a model without a training step reads in its evaluations: every one but the
    // metrics' accumulators.
    #readByAll() {
        const metrics = new Set(this.#built.metricVariables);
        return [...this.#built.graph.variables.keys()].filter((name) => !metrics.has(name));
    }
}
