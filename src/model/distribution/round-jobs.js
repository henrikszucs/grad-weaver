// The training batches of rounds (rounds.js), given to the replicas. A replica whose steps do not
// hold the host's thread (a GPU, another instance) takes up to two at a time, so that its next one
// is there while it computes and while the host computes its own; one whose steps do, one at a time.
// Every place is kept filled: those first that do not hold the thread (they compute meanwhile, at no
// cost to the host), of them the one expected to have the batch done first, from the seconds a
// batch takes there (a replica's first batch, which prepares its plans, does not count). A faster
// replica so trains on more batches. Before a batch of the host's own, which holds the thread, the
// others' answers that came are taken in (a pause), so that their next batches leave first. A
// batch whose replica is lost runs on another.

import { pause } from "../pause.js";
import { blocks } from "../together.js";

// The weight of the last batch in a replica's seconds per batch.
const LAST = 0.3;

export class RoundJobs {
    #replicas;
    // Replica -> batches on their way there, its seconds per batch, when its last one ended, and
    // how many it has done.
    #busy = new Map();
    #seconds = new Map();
    #ended = new Map();
    #done = new Map();
    #waiting = [];

    /** `replicas`: the model's, an array that loses those that are gone (replicas.js). */
    constructor(replicas) {
        this.#replicas = replicas;
    }

    // How many batches may be on their way at once: every place on the replicas, and one waiting.
    get width() {
        return this.#live().reduce((sum, replica) => sum + this.#places(replica), 0) + 1;
    }

    /** The mean seconds of a batch on the replicas, or null before one has run. */
    get seconds() {
        const known = [...this.#seconds.values()];
        return known.length === 0 ? null : known.reduce((sum, each) => sum + each, 0) / known.length;
    }

    /** The batches a replica trained on, for model.distribution(). */
    report(replica) {
        return { "jobs": this.#done.get(replica) ?? 0 };
    }

    /** Runs `task(replica)` on a replica with a place (see above), once one has one. */
    async run(task) {
        for (;;) {
            const replica = this.#choose();
            if (replica === null) {
                await new Promise((resolve) => this.#waiting.push(resolve));
                continue;
            }
            try {
                return await this.#start(replica, task);
            } catch (error) {
                if (replica.device.alive !== false || this.#live().length === 0) {
                    throw error;
                }
            }
        }
    }

    #live() {
        return this.#replicas.filter((replica) => replica.device.alive !== false);
    }

    #places(replica) {
        return blocks(replica) ? 1 : 2;
    }

    // A replica with a place, one that does not block first, of those the one that would have the
    // batch done first; or null where none has a place.
    #choose() {
        let best = null;
        for (const replica of this.#live()) {
            const busy = this.#busy.get(replica) ?? 0;
            if (busy >= this.#places(replica)) {
                continue;
            }
            const rank = [blocks(replica) ? 1 : 0, (busy + 1) * (this.#seconds.get(replica) ?? 0)];
            if (best === null || rank[0] < best.rank[0] || (rank[0] === best.rank[0] && rank[1] < best.rank[1])) {
                best = { replica, rank };
            }
        }
        return best?.replica ?? null;
    }

    async #start(replica, task) {
        this.#busy.set(replica, (this.#busy.get(replica) ?? 0) + 1);
        try {
            if (blocks(replica) && this.#live().some((other) => other !== replica && (this.#busy.get(other) ?? 0) > 0)) {
                await pause();
            }
            const started = performance.now();
            const result = await task(replica);
            // A batch's own seconds: from when it started, or the one before it ended there.
            const ended = performance.now();
            const seconds = (ended - Math.max(started, this.#ended.get(replica) ?? started)) / 1000;
            const before = this.#seconds.get(replica);
            if (this.#done.has(replica)) {
                this.#seconds.set(replica, before === undefined ? seconds : (1 - LAST) * before + LAST * seconds);
            }
            this.#ended.set(replica, ended);
            this.#done.set(replica, (this.#done.get(replica) ?? 0) + 1);
            return result;
        } finally {
            this.#busy.set(replica, this.#busy.get(replica) - 1);
            this.#waiting.splice(0).forEach((resolve) => resolve());
        }
    }
}
