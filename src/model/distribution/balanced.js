// A model on several resources as a load balancer (distribution: "replicas", see
// docs/plans/2026-12-10-distributed-training.md): training splits each batch by `shares`, as
// Parallel does (model/parallel.js), by default so that all resources finish at the same time
// (speed-shares.js; in groups where the division would change what a step computes, so that the
// timing never does); a prediction, or a batch of an evaluation, is a job that goes whole to the
// resource that is free (router.js). A resource other than the primary that is lost is done without
// (`onLost: "continue"`). Where another resource alone would be the fastest primary, the primary
// moves there before the next pass, with every variable, the optimizer's state too; the first
// resource, the training machine's, then keeps a copy of them after every epoch, and takes over
// from it again if the moved primary is lost: the pass starts again from that copy.

import { sizeOf } from "../../core/graph/shape.js";
import { PLACE, Tensor } from "../../core/tensor/index.js";
import { batchFeeds, valuesOf } from "../feeds.js";
import { Parallel } from "../parallel.js";
import { STEPS } from "../replica.js";
import { replicaOn } from "../replicas.js";
import { blocks } from "../together.js";
import { copiesOf, giveTo, groupsOf } from "../values.js";
import { Router } from "./router.js";
import { FixedShares } from "./shares.js";
import { SpeedShares } from "./speed-shares.js";

// What an evaluation throws whose metrics went with a lost replica, or a pass whose moved primary
// was lost: the runner runs it again.
export const AGAIN = new Error("A resource was lost with the metrics it had counted.");

/**
 * Throws AGAIN where one of `replicas` (those that counted a pass's metrics, or undefined) is
 * lost: its batches ran again elsewhere for the losses, but what it had counted went with it.
 */
export function requireCounted(replicas) {
    if ([...replicas ?? []].some((replica) => replica.device.alive === false)) {
        throw AGAIN;
    }
}

// On the host: what a prediction can be given to any replica with.
const onHost = (tensor) => !(tensor instanceof Tensor) || tensor.disposed || tensor[PLACE] === null;

// The seconds a replica's step spends exchanging gradients and weights with the primary, from the
// link to its instance (none for a resource of this process): float32 values of the variables
// that every replica holds, each way.
function exchangeOf(built, replicas) {
    const bytes = built.replicated.reduce((sum, name) => sum + 4 * sizeOf(built.graph.getVariable(name).shape), 0);
    return (index) => {
        const link = replicas[index]?.device?.link;
        return link ? bytes / link.bytesPerSecond + 2 * link.latency : 0;
    };
}

// True where what a training step computes depends on how its batch is divided: its training pass
// assigns what it calculates from the samples (BatchNormalization's averages, of a share's
// statistics, by which it normalizes). Shares by speed then divide a batch in groups, so that a
// training does not follow the timing (step 19 of the distribution plan).
const followsDivision = (built) => [built.split, ...(built.phases ?? []).map((phase) => phase.split)].some((split) => split?.assigned.length > 0);

function sharesFor(built, replicas, shares) {
    if (shares === "speed") {
        return new SpeedShares(replicas.map(blocks), exchangeOf(built, replicas), followsDivision(built));
    }
    return new FixedShares(shares === "equal" ? replicas.map(() => 1) : shares);
}

export class Balanced extends Parallel {
    #built;
    #replicas;
    #router;
    #compile;
    #shares;
    #speedShares = null;
    // A pass's stores -> the replicas that counted metrics in them.
    #counted = new WeakMap();
    // The first primary, the training machine's; once the primary moved, the values of every
    // variable as of the last epoch ([[names, values]] by group), which it takes over with.
    #home;
    #saved = null;
    // The replica the primary moves to before the next pass, or null.
    #pending = null;

    /** `shares`: "speed", "equal" or a number per replica; `onLost` (src/types/model.d.ts). */
    constructor(built, replicas, { shares, onLost = "continue" }, compile) {
        const sharing = sharesFor(built, replicas, shares);
        super(built, replicas, { "shares": sharing, "goesOn": onLost === "continue" });
        this.#built = built;
        this.#replicas = replicas;
        this.#router = new Router(replicas);
        this.#compile = compile;
        this.#shares = shares;
        this.#speedShares = sharing instanceof SpeedShares ? sharing : null;
        this.#home = replicas[0];
    }

    // How many batches of an evaluation are on their way: one for each replica, and one waiting.
    get jobs() {
        return this.#replicas.length + 1;
    }

    report() {
        return super.report().map((each, index) => ({ ...each, ...this.#router.report(this.#replicas[index]) }));
    }

    /** What model.diagnostics() tells of the replica at `index`: "resource-idle" where it gets no part of a batch. */
    notesOf(index) {
        const { share, cost, measuring } = this.report()[index] ?? {};
        if (measuring !== false || share !== 0 || cost === null || cost === undefined || this.#replicas[index].device.alive === false) {
            return [];
        }
        const resource = this.#replicas[index].resource;
        const ms = (seconds) => `${(seconds * 1000).toFixed(seconds < 0.01 ? 2 : 1)} ms`;
        // Measured at one size (shares in groups: speed-shares.js), a cost holds its fixed part in `each`.
        const takes = cost.fixed > 0 ? `takes ${ms(cost.fixed)} however small, and ${ms(cost.each)} more per sample` : `takes ${ms(cost.each)} per sample`;
        return [{
            "level": "info", "code": "resource-idle", resource, "ops": [], "layers": [],
            "message": `Resource "${resource}" gets no part of a training batch: a part there ${takes}, which would make a step longer than the others take without it.`
        }];
    }

    // A training step as Parallel's; a batch of an evaluation is a job. A step whose moved primary
    // was lost goes back to the copy, and its pass starts again.
    async step(name, batch, stores, options) {
        try {
            return await this.#step(name, batch, stores, options);
        } catch (error) {
            if (this.recover()) {
                throw AGAIN;
            }
            throw error;
        }
    }

    #step(name, batch, stores, options) {
        if (options.learningRate !== null) {
            return super.step(name, batch, stores, options).finally(() => {
                this.#pending = this.#speedShares?.move ?? null;
            });
        }
        const feeds = batchFeeds(batch, this.#built);
        return this.#router.run(name, batch.size, async (replica) => {
            await this.refresh([replica]);
            const losses = valuesOf(await replica.run(name, { feeds, "variables": stores[this.#replicas.indexOf(replica)] }, 0));
            this.#counted.set(stores, (this.#counted.get(stores) ?? new Set()).add(replica));
            return losses;
        });
    }

    async metrics(stores) {
        requireCounted(this.#counted.get(stores));
        return super.metrics(stores);
    }

    /**
     * A prediction of the step `name` on `inputs`: `predict(replica)` on the replica that is free;
     * on the primary where an input is on a GPU, as the results then stay there.
     */
    async predict(name, inputs, predict) {
        if (!inputs.every(onHost)) {
            return predict(this.#replicas[0]);
        }
        const size = inputs.find((tensor) => tensor !== null)?.shape?.[0] ?? 1;
        return this.#router.run(name, size, async (replica) => {
            await this.refresh([replica]);
            return predict(replica);
        });
    }

    // Before a pass (model-pass.js): the primary moves where measuring said it is fastest.
    async beforePass() {
        const index = this.#pending;
        this.#pending = null;
        if (index === null || index >= this.#replicas.length || this.#replicas[index].device.alive === false) {
            return;
        }
        const old = this.#replicas[0];
        const there = this.#replicas[index];
        const fresh = replicaOn(this.#built, there.resource, this.#compile, STEPS.primary);
        try {
            await fresh.ready?.();
            this.#saved = await this.#copy(old, fresh);
        } catch (error) {
            fresh.dispose();
            throw error;
        }
        there.dispose();
        this.#replicas[index] = old;
        this.#replicas[0] = fresh;
        this.#reshare();
    }

    // After a pass of training: the training machine keeps a copy of a moved primary's variables.
    async afterPass(training) {
        if (training && this.#replicas[0] !== this.#home && this.#replicas[0].device.alive !== false) {
            this.#saved = await this.#copy(this.#replicas[0]);
        }
    }

    /**
     * Where the primary moved and was lost: the training machine's replica takes over with the
     * last copy, and true. The runner asks before every call (runner.requireResource()).
     */
    recover() {
        const primary = this.#replicas[0];
        if (primary === this.#home || primary.device.alive !== false || this.#home.device.alive === false || this.#saved === null) {
            return false;
        }
        for (const [names, values] of this.#saved) {
            giveTo(this.#home.variables, names, values);
        }
        this.#replicas[this.#replicas.indexOf(this.#home)] = primary;
        this.#replicas[0] = this.#home;
        this.#saved = null;
        this.#reshare();
        return true;
    }

    // The replicas are in a new order: their shares are measured again.
    #reshare() {
        const sharing = sharesFor(this.#built, this.#replicas, this.#shares);
        this.reorder(sharing);
        this.#speedShares = sharing instanceof SpeedShares ? sharing : null;
        this.#pending = null;
    }

    // Copies every variable of a replica, and gives them to `to` if given: [[names, values]] by group.
    async #copy(from, to = null) {
        const groups = [];
        for (const names of groupsOf(this.#built.graph, [...this.#built.graph.variables.keys()])) {
            const values = await copiesOf(from.variables, names);
            if (to !== null) {
                giveTo(to.variables, names, values);
            }
            groups.push([names, values]);
        }
        return groups;
    }
}
