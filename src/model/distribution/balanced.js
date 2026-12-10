// A model on several resources as a load balancer (distribution: "replicas", see
// docs/plans/2026-12-10-distributed-training.md): training splits each batch by `shares`, as
// Parallel does (model/parallel.js), by default so that all resources finish at the same time
// (speed-shares.js); a prediction, or a batch of an evaluation, is a job that goes whole to the
// resource that is free (router.js). A resource other than the primary that is lost is done without.

import { PLACE, Tensor } from "../../core/tensor/index.js";
import { batchFeeds, valuesOf } from "../feeds.js";
import { Parallel } from "../parallel.js";
import { blocks } from "../together.js";
import { Router } from "./router.js";
import { FixedShares } from "./shares.js";
import { SpeedShares } from "./speed-shares.js";

// What an evaluation throws whose metrics went with a lost replica: the runner runs it again.
export const AGAIN = new Error("A resource was lost with the metrics it had counted.");

// On the host: what a prediction can be given to any replica with.
const onHost = (tensor) => !(tensor instanceof Tensor) || tensor.disposed || tensor[PLACE] === null;

function sharesFor(replicas, shares) {
    if (shares === "speed") {
        return new SpeedShares(replicas.map(blocks));
    }
    return new FixedShares(shares === "equal" ? replicas.map(() => 1) : shares);
}

export class Balanced extends Parallel {
    #built;
    #replicas;
    #router;
    // A pass's stores -> the replicas that counted metrics in them.
    #counted = new WeakMap();

    /** `shares`: "speed", "equal" or a number per replica (src/types/model.d.ts). */
    constructor(built, replicas, { shares }) {
        super(built, replicas, { "shares": sharesFor(replicas, shares), "goesOn": true });
        this.#built = built;
        this.#replicas = replicas;
        this.#router = new Router(replicas);
    }

    // How many batches of an evaluation are on their way: one for each replica, and one waiting.
    get jobs() {
        return this.#replicas.length + 1;
    }

    report() {
        return super.report().map((each, index) => ({ ...each, ...this.#router.report(this.#replicas[index]) }));
    }

    // A training step as Parallel's; a batch of an evaluation is a job.
    step(name, batch, stores, options) {
        if (options.learningRate !== null) {
            return super.step(name, batch, stores, options);
        }
        const feeds = batchFeeds(batch, this.#built.inputNames, this.#built.targetNames);
        return this.#router.run(name, batch.size, async (replica) => {
            await this.refresh([replica]);
            const losses = valuesOf(await replica.run(name, { feeds, "variables": stores[this.#replicas.indexOf(replica)] }, 0));
            this.#counted.set(stores, (this.#counted.get(stores) ?? new Set()).add(replica));
            return losses;
        });
    }

    async metrics(stores) {
        if ([...this.#counted.get(stores) ?? []].some((replica) => replica.device.alive === false)) {
            throw AGAIN;
        }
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
        const size = inputs[0]?.shape?.[0] ?? 1;
        return this.#router.run(name, size, async (replica) => {
            await this.refresh([replica]);
            return predict(replica);
        });
    }
}
