// The kept steps of Computations and eager ops (step.js): those of the last signatures, by key
// (signature.js), each on its resource, up to a number of steps and, where given, of bytes that
// they hold. A step dropped, the oldest past a limit, a removed resource's, or every one at
// clear(), is disposed, once no call runs it any more. Every cache lets go of a removed resource's
// steps before its device goes (backend/resources.js).

import { onRemoval } from "../../backend/resources.js";

// The caches open now, told of each resource removed.
const open = new Set();
let listening = false;

export class StepCache {
    #limit;
    #byteLimit;
    // key -> step, oldest first (a Map keeps the order in which keys were set).
    #steps = new Map();
    // The bytes that the steps measured so far hold (measure()).
    #bytes = 0;

    /**
     * - limit:     the most steps kept, a positive integer
     * - byteLimit: the most bytes that they may hold between runs, or Infinity; the newest step
     *              is kept whatever it holds
     */
    constructor(limit, byteLimit = Infinity) {
        this.#limit = limit;
        this.#byteLimit = byteLimit;
        open.add(this);
        if (!listening) {
            listening = true;
            onRemoval((id) => open.forEach((cache) => cache.dropResource(id)));
        }
    }

    /** The number of steps kept. */
    get size() {
        return this.#steps.size;
    }

    /** The bytes that the steps kept hold, as measured after their first runs. */
    get bytes() {
        return this.#bytes;
    }

    /** The steps kept, oldest first (for tests and tools: their executables' plans). */
    steps() {
        return [...this.#steps.values()];
    }

    /** The step of `key`, now the newest; undefined if none is kept. */
    get(key) {
        const step = this.#steps.get(key);
        if (step !== undefined) {
            this.#steps.delete(key);
            this.#steps.set(key, step);
        }
        return step;
    }

    /** Keeps `step` as the newest, dropping the oldest past the limit. */
    set(key, step) {
        step.bytes = 0;
        this.#steps.set(key, step);
        this.#trim();
    }

    /**
     * Counts what a step holds now that its first run has prepared it, and drops the oldest steps
     * while they hold more than the byte limit. Nothing for a step no longer kept.
     */
    measure(key, step) {
        if (this.#steps.get(key) === step) {
            this.#bytes += step.executable.heldBytes - step.bytes;
            step.bytes = step.executable.heldBytes;
            this.#trim();
        }
    }

    /** Drops the steps of resource `id`. */
    dropResource(id) {
        for (const [key, step] of [...this.#steps]) {
            if (step.resource === id) {
                this.#drop(key);
            }
        }
    }

    /** Drops every step. */
    clear() {
        [...this.#steps.keys()].forEach((key) => this.#drop(key));
    }

    /** Drops every step, and is no longer told of removed resources. */
    close() {
        this.clear();
        open.delete(this);
    }

    #trim() {
        while (this.#steps.size > this.#limit || (this.#bytes > this.#byteLimit && this.#steps.size > 1)) {
            const [oldest] = this.#steps.keys();
            this.#drop(oldest);
        }
    }

    #drop(key) {
        const step = this.#steps.get(key);
        this.#steps.delete(key);
        this.#bytes -= step.bytes ?? 0;
        step.dropped = true;
        if (step.running === 0) {
            step.executable.dispose();
        }
    }
}
