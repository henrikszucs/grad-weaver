// Data parallelism: a model on several resources (see "Multiple resources" in
// docs/plans/2026-11-27-core-architecture.md). Each batch is split into shares, one per resource:
// as equal as can be, or as `shares` says (distribution/shares.js). In a training step every
// resource runs the gradient step (model/build/split.js) on its share, at the same time where it
// can (together.js); the gradients are averaged on the host, weighted by the shares' sizes, in
// float64; the primary (the first resource) runs the update with them, and gives the others the
// variables that changed. Only the primary updates weights, so all resources hold the same ones,
// although their arithmetic differs. Evaluations split their batches the same way; each resource
// counts its share's metrics in accumulators of its own, which are added up on the primary. The
// losses of a step are sums over its samples, so the shares' add up. Where samples or classes have
// weights, the primary first calculates what the whole batch's mean losses are divided by, and each
// share divides by it.

import { Tensor, VALUES } from "../core/tensor/index.js";
import { addedUp, sharesOfBatch, weightedMean } from "./batch-shares.js";
import { BATCH_WEIGHT, LEARNING_RATE } from "./build/index.js";
import { runStage } from "./distribution/sections/stage.js";
import { FixedShares } from "./distribution/shares.js";
import { batchFeeds, targetFeeds } from "./feeds.js";
import { runTogether } from "./together.js";
import { copiesOf, giveTo, groupsOf } from "./values.js";

export class Parallel {
    #built;
    // The replicas (replica.js), the primary first.
    #replicas;
    // How a batch is divided among the replicas in #live (their indices, the primary first).
    #shares;
    #live;
    // Whether training goes on without a replica that is lost, the primary computing its share.
    #goesOn;
    // Replicas that do not hold the primary's values of every variable they read: all but the
    // primary at the start and after importWeights(), and one that had no share of the last step.
    #stale;
    // Replica -> the promise of its refresh.
    #refreshing = new Map();

    constructor(built, replicas, { shares = new FixedShares(replicas.map(() => 1)), goesOn = false } = {}) {
        this.#built = built;
        this.#replicas = replicas;
        this.#shares = shares;
        this.#live = replicas.map((_, index) => index);
        this.#goesOn = goesOn;
        this.#stale = new Set(replicas.slice(1));
    }

    // The replica whose GPU a pass's batches stay on: none, since they are split on the host.
    get batchesOn() {
        return null;
    }

    get goesOn() {
        return this.#goesOn;
    }

    // How a batch is divided now, for model.distribution(): per replica its part of 1, and what
    // was measured (SpeedShares.report()).
    report() {
        const { shares, costs, measuring } = this.#shares.report();
        const at = (index, values) => (this.#live.includes(index) ? values?.[this.#live.indexOf(index)] : undefined);
        return this.#replicas.map((_, index) => ({ "share": at(index, shares) ?? 0, "cost": at(index, costs) ?? null, measuring }));
    }

    // The samples of a replica's share of a batch of `size`, as the batches are divided now.
    shareOf(index, size) {
        return Math.round(this.report()[index].share * size);
    }

    // The primary's variables changed outside a step (importWeights(), setWeights()): the others get
    // them before their next step.
    weightsChanged() {
        this.#stale = new Set(this.#replicas.slice(1));
    }

    // The replicas were put in another order (a primary that moved, distribution/balanced.js): from
    // now on batches are divided by `shares` among all of them, and all but the primary get its
    // weights before their next step.
    reorder(shares) {
        this.#shares = shares;
        this.#live = this.#replicas.map((_, index) => index);
        this.weightsChanged();
    }

    // Replicas were dropped (dropRemoved()): `stay` are the indices of those that did not go.
    dropped(stay) {
        this.#only(this.#live.filter((index) => stay.includes(index)));
        this.#live = this.#live.map((index) => stay.indexOf(index));
    }

    // From now on, batches are divided among the replicas `live`, of those they were until now.
    #only(live) {
        if (live.length < this.#live.length) {
            this.#shares.keep(live.map((index) => this.#live.indexOf(index)));
            this.#live = live;
        }
    }

    /**
     * A step on a batch, split into shares: the step `name` (the gradient step, or an
     * evaluation) on every replica, with its store of the pass (`stores`, one per replica, for
     * its metrics' accumulators). `step` is the training step count and `learningRate` that of a
     * training step, null for an evaluation: a training step then runs the update on the primary
     * and gives the others the variables that changed. Resolves to the step's loss sums.
     */
    async step(name, batch, stores, { step, learningRate, apply = false }) {
        const begun = performance.now();
        if (this.#goesOn) {
            this.#only(this.#live.filter((index) => index === 0 || this.#replicas[index].device.alive !== false));
        }
        const { "sizes": given, alone } = this.#shares.next(batch.size);
        const sizes = this.#replicas.map((_, index) => (this.#live.includes(index) ? given[this.#live.indexOf(index)] : 0));
        const shares = sharesOfBatch(batch, sizes, this.#replicas, this.#built);
        const results = new Array(shares.length).fill(null);
        const seconds = this.#live.map(() => null);
        // With the primary alone, its gradients stay where the update takes them.
        const only = learningRate !== null && shares.length === 1 && shares[0].index === 0;
        const count = name === "gradients" ? this.#built.split.losses : null;
        let divisors = {};
        const run = async (share) => {
            const start = performance.now();
            const feeds = { ...batchFeeds(share, this.#built), ...divisors };
            // Each share draws random numbers of its own (Dropout).
            const randomStep = learningRate === null ? 0 : step * this.#replicas.length + share.index;
            const on = (index) => {
                const replica = this.#replicas[index];
                const variables = stores[index];
                if (!only) {
                    return replica.run(name, { feeds, variables, "samples": share.samples }, randomStep).then((tensors) => tensors.map((tensor) => ({ "host": tensor, "kept": tensor })));
                }
                const fetches = this.#built.split.gradients.fetches.map((_, position) => position < count);
                return runStage(replica, name, { feeds, variables, "batch": share.size, "stays": fetches.map((loss) => !loss), "leaves": fetches, "samples": share.samples }, randomStep);
            };
            results[shares.indexOf(share)] = await on(share.index).catch((error) => {
                if (this.#goesOn && share.index !== 0 && this.#replicas[share.index].device.alive === false) {
                    return on(0);
                }
                throw error;
            });
            seconds[this.#live.indexOf(share.index)] = (performance.now() - start) / 1000;
        };
        try {
            await this.refresh(shares.map((share) => this.#replicas[share.index]));
            if (name === "gradients") {
                divisors = await this.#divisors(batch);
            }
            if (alone) {
                for (const share of shares) {
                    await run(share);
                }
            } else {
                await runTogether(shares, (share) => this.#replicas[share.index], run);
            }
            const sums = new Array(count ?? results[0].length).fill(0).map((_, position) => results.reduce((sum, fetched) => sum + fetched[position].host[VALUES][0], 0));
            if (learningRate !== null) {
                await this.#update(shares, results, { step, learningRate, apply, "weight": this.#weightOf(batch, sums) });
                this.#shares.record(batch.size, given, alone ? seconds : seconds.map(() => null), (performance.now() - begun) / 1000);
            }
            return sums;
        } finally {
            results.forEach((fetched) => fetched?.forEach(({ host, kept }) => [host, kept].forEach((value) => value?.dispose())));
            shares.forEach((share) => [...share.x, ...share.y, ...share.weights].forEach((tensor) => tensor.dispose()));
            Object.values(divisors).forEach((tensor) => tensor.dispose());
        }
    }

    // What the gradient step is fed besides a share, where losses have weights: the divisors of the
    // whole batch's mean losses, by their inputs' names.
    async #divisors(batch) {
        const { divisors, divisorInputs } = this.#built.split;
        if (divisors === null) {
            return {};
        }
        const [primary] = this.#replicas;
        const values = await primary.run("divisors", { "feeds": targetFeeds(batch, this.#built), "variables": primary.variables }, 0);
        return Object.fromEntries(divisorInputs.map((input, index) => [input, values[index]]));
    }

    /**
     * The current value of every metric from the replicas' accumulators of a pass (`stores`):
     * added up on the primary, which computes the results. Resolves to its results (tensors).
     * Where training goes on without a lost replica, what that one had counted is not in them.
     */
    async metrics(stores) {
        const [primary] = this.#replicas;
        const merged = primary.variables.withOwn(this.#built.metricVariables);
        try {
            const names = this.#built.metricVariables;
            const counted = this.#goesOn ? stores.filter((_, index) => index === 0 || this.#replicas[index].device.alive !== false) : stores;
            const copies = await Promise.all(counted.map((store) => copiesOf(store, names)));
            names.forEach((name, index) => merged.set(name, addedUp(copies.map((values) => values[index]))));
            return await primary.run("metrics", { "variables": merged });
        } finally {
            merged.dispose();
        }
    }

    // What a batch weighs in a group of gradient accumulation (build/accumulate.js), from its sums.
    #weightOf(batch, sums) {
        const { lossDivisors } = this.#built;
        return lossDivisors.length === 1 && lossDivisors[0] !== null ? sums[lossDivisors[0]] : batch.size;
    }

    // The update on the primary, with the shares' gradients and assigned values averaged, then the
    // others that take part given what changed. With accumulation, `apply` ends a group's.
    async #update(shares, results, { step, learningRate, apply, weight }) {
        const { trained, assigned, losses } = this.#built.split;
        const changed = [...trained, ...assigned];
        const sizes = shares.map((share) => share.size);
        const alone = shares.length === 1 && this.#built.split.residuals.length === 0 ? results[0] : null;
        const means = alone === null ? changed.map(({ input }, position) => weightedMean(results.map((fetched) => fetched[losses + position].host), sizes, this.#built.graph.inputs.get(input).dtype)) : [];
        const rate = new Tensor([learningRate], [], { "dtype": "float64" });
        const accumulating = this.#built.apply !== null;
        const weighs = accumulating ? new Tensor([weight], [], { "dtype": "float64" }) : null;
        const feeds = Object.fromEntries(changed.map(({ input }, position) => [input, means[position] ?? alone[losses + position].kept]));
        const [primary] = this.#replicas;
        try {
            await primary.run("update", { "feeds": { ...feeds, [LEARNING_RATE]: rate, ...(accumulating ? { [BATCH_WEIGHT]: weighs } : {}) }, "variables": primary.variables }, step);
            if (apply) {
                await primary.run("apply", { "feeds": { [LEARNING_RATE]: rate }, "variables": primary.variables }, step);
            }
        } finally {
            [...means, rate, weighs].forEach((tensor) => tensor?.dispose());
        }
        const active = new Set(shares.map((share) => this.#replicas[share.index]));
        const others = this.#replicas.slice(1);
        others.filter((replica) => !active.has(replica)).forEach((replica) => this.#stale.add(replica));
        const replicated = new Set(this.#built.replicated);
        // Until a group's update, only what the layers assign changes.
        const moved = accumulating && !apply ? assigned : changed;
        await this.#broadcast(moved.map(({ variable }) => variable).filter((name) => replicated.has(name)), others.filter((replica) => active.has(replica)));
    }

    /** Gives those of `replicas` that do not hold the primary's current weights all of them. */
    async refresh(replicas) {
        await Promise.all(replicas.filter((replica) => this.#stale.has(replica)).map((replica) => {
            if (!this.#refreshing.has(replica)) {
                this.#refreshing.set(replica, this.#broadcast(this.#built.replicated, [replica]).then(() => this.#stale.delete(replica)).finally(() => this.#refreshing.delete(replica)));
            }
            return this.#refreshing.get(replica);
        }));
    }

    // Gives `replicas` the primary's values of the variables `names`.
    async #broadcast(names, replicas) {
        for (const group of replicas.length === 0 ? [] : groupsOf(this.#built.graph, names)) {
            const values = await copiesOf(this.#replicas[0].variables, group);
            replicas.forEach((replica) => giveTo(replica.variables, group, values));
        }
    }
}
