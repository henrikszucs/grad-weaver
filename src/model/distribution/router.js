// Gives jobs that do not depend on each other (predictions, the batches of an evaluation) to the
// replicas of a model: whichever is free takes the next one, the fastest of several. A free replica
// is passed over where the faster ones would have done all that waits before it had done one job;
// and the host's own, whose step holds the thread that gives the others their work, where that
// would cost more than it gains. Each replica's speed is learned from the jobs it did.

import { blocks, haveLeft } from "../together.js";
import { pause } from "../pause.js";

// The weight of the last job in what a replica is expected to take.
const LAST = 0.3;
// A host step may take this many times as long as the fastest other replica's: that one does one
// job more while the host computes, which no one gives it the next one after.
const HOST_LIMIT = 2;

export class Router {
    #replicas;
    // Replica -> { busy, run }: the job it computes.
    #running = new Map();
    // Kind of job and replica -> { seconds (per sample, or null), sizes, jobs }.
    #speeds = new Map();
    #waiting = [];
    // Counts the steps that held the thread: a job they ran into looks slower than it was.
    #held = 0;

    /** `replicas`: the model's, an array that loses those that are gone (replicas.js). */
    constructor(replicas) {
        this.#replicas = replicas;
    }

    /**
     * Runs `task(replica)` on the replica that can have it done first, once one is free. `kind`
     * names jobs of one kind (a step's name) and `size` is the job's samples. Resolves to what the
     * task resolves to. Where its replica is lost meanwhile, the job runs again on another.
     */
    run(kind, size, task) {
        return new Promise((resolve, reject) => {
            this.#waiting.push({ kind, size, task, resolve, reject });
            this.#dispatch();
        });
    }

    /** The jobs a replica did, for model.distribution(). */
    report(replica) {
        return { "jobs": [...this.#speeds.values()].reduce((sum, each) => sum + (each.get(replica)?.jobs ?? 0), 0) };
    }

    #live() {
        return this.#replicas.filter((replica) => replica.device.alive !== false);
    }

    #dispatch() {
        while (this.#waiting.length > 0) {
            if (this.#live().length === 0) {
                const { reject } = this.#waiting.shift();
                try {
                    this.#replicas[0].requireResource();
                } catch (error) {
                    reject(error);
                }
                continue;
            }
            const replica = this.#choose(this.#waiting[0]);
            if (replica === null) {
                return;
            }
            this.#start(replica, this.#waiting.shift());
        }
    }

    #speedOf(kind, replica) {
        if (!this.#speeds.has(kind)) {
            this.#speeds.set(kind, new Map());
        }
        const speeds = this.#speeds.get(kind);
        if (!speeds.has(replica)) {
            speeds.set(replica, { "seconds": null, "sizes": new Set(), "jobs": 0 });
        }
        return speeds.get(replica);
    }

    // The replica that takes a job now, or null where it waits for one that is busy.
    #choose({ kind }) {
        const all = this.#live().map((replica) => ({ replica, "blocks": blocks(replica), "busy": this.#running.has(replica), "seconds": this.#speedOf(kind, replica).seconds }));
        const free = all.filter((each) => !each.busy);
        const away = all.filter((each) => !each.blocks);
        const fastest = Math.min(...all.map((each) => each.seconds ?? Infinity));
        // One that has not shown its speed shows it first.
        const order = (a, b) => (a.seconds ?? -1) - (b.seconds ?? -1);
        const [next] = free.filter((each) => !each.blocks).sort(order);
        if (next !== undefined && (next.seconds === null || next.seconds <= fastest * (this.#waiting.length + 1))) {
            return next.replica;
        }
        const [host] = free.filter((each) => each.blocks).sort(order);
        // The host's replicas share one thread: one at a time.
        if (host === undefined || all.some((each) => each.blocks && each.busy)) {
            return null;
        }
        if (away.length === 0) {
            return host.replica;
        }
        const shown = away.every((each) => each.seconds !== null);
        return shown && (host.seconds === null || host.seconds <= HOST_LIMIT * Math.min(...away.map((each) => each.seconds))) ? host.replica : null;
    }

    async #start(replica, job) {
        const { kind, size, task, resolve, reject } = job;
        const holds = blocks(replica);
        const others = [...this.#running].map(([each, { run }]) => ({ "replica": each, run }));
        const state = { "run": null };
        this.#running.set(replica, state);
        let start;
        let held;
        const compute = async () => {
            if (holds) {
                await haveLeft(others);
                this.#held++;
            }
            start = performance.now();
            held = this.#held;
            return task(replica);
        };
        state.run = compute();
        try {
            const result = await state.run;
            this.#learn(this.#speedOf(kind, replica), size, (performance.now() - start) / 1000, holds || held === this.#held);
            resolve(result);
        } catch (error) {
            if (replica.device.alive === false && this.#live().length > 0) {
                this.#waiting.unshift(job);
            } else {
                reject(error);
            }
        }
        if (holds) {
            // What the others answered while the thread was held is heard before the next job.
            await pause();
        }
        this.#running.delete(replica);
        this.#dispatch();
    }

    // A job's time, unless it was the first of its size, which prepares the compiled step, or a
    // step on the host ran meanwhile (`clean` is false).
    #learn(speed, size, seconds, clean) {
        speed.jobs++;
        const prepared = speed.sizes.has(size) || speed.jobs > 2;
        if (speed.sizes.size < 16) {
            speed.sizes.add(size);
        }
        if (clean && prepared) {
            const each = seconds / Math.max(size, 1);
            speed.seconds = speed.seconds === null ? each : (1 - LAST) * speed.seconds + LAST * each;
        }
    }
}
