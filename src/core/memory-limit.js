// The limits of resources' memory (addResource({ memory })): the most the library allocates on a
// resource, counted as gw.memory() counts it. Every device asks requireRoom() before it allocates.
// Where there is no room, the plans of compiled steps that were not used last (their buffers,
// executable/prepared-plans.js) are given up first, the longest unused one first: they are made
// again when their step runs again, which costs time, not results.

import { OutOfMemoryError } from "../errors.js";
import { bytesIn } from "./memory.js";

// Resource id -> its Limit.
const limits = new Map();

class Limit {
    bytes;
    // Token -> frees that plan; the one used last comes last.
    #plans = new Map();

    constructor(bytes) {
        this.bytes = bytes;
    }

    // A plan is used now (or about to be made): it stays until another one is used.
    use(token, free) {
        this.#plans.delete(token);
        this.#plans.set(token, free);
    }

    forget(token) {
        this.#plans.delete(token);
    }

    // Frees the plan that was not used for the longest time; false if there is none but the last.
    freeOne() {
        if (this.#plans.size < 2) {
            return false;
        }
        const [token, free] = this.#plans.entries().next().value;
        this.#plans.delete(token);
        free();
        return true;
    }
}

/** Limits a resource to `bytes`, or with undefined ends its limit. */
export function limitMemory(resource, bytes) {
    if (bytes === undefined) {
        limits.delete(resource);
    } else {
        limits.set(resource, new Limit(bytes));
    }
}

/** The limit of a resource ({ bytes, use(), forget() }), or undefined. */
export function limitOf(resource) {
    return limits.get(resource);
}

/** Throws an OutOfMemoryError where `byteLength` bytes more would be over the resource's limit. */
export function requireRoom(resource, byteLength) {
    const limit = limits.get(resource);
    while (limit !== undefined && bytesIn(resource) + byteLength > limit.bytes) {
        if (!limit.freeOne()) {
            throw new OutOfMemoryError(resource, byteLength, { "limit": limit.bytes, "used": bytesIn(resource) });
        }
    }
}

/**
 * Runs `look()` without the limit of a resource: for a plan that is made only to be looked at and
 * freed at once (model.plan()), which must not push out those in use.
 */
export function withoutLimit(resource, look) {
    const limit = limits.get(resource);
    limits.delete(resource);
    try {
        return look();
    } finally {
        if (limit !== undefined) {
            limits.set(resource, limit);
        }
    }
}
