// The limits of resources' memory (addResource({ memory })): the most the library allocates on a
// resource, counted as gw.memory() counts it. Every device asks requireRoom() before it allocates.
// Where there is no room, the plans of compiled steps that were not used last (their buffers,
// executable/prepared-plans.js) are given up first, the longest unused one first: they are made
// again when their step runs again, which costs time, not results. And accounts: what an offer
// lets another instance use of a resource (offerResources({ memory })), charged with what the
// resource gains or loses while this instance answers that instance's requests.

import { OutOfMemoryError } from "../errors.js";
import { bytesIn } from "./memory.js";

// Resource id -> its Limit.
const limits = new Map();
// Resource id -> the accounts charged now: Set of { account, start } (bytesIn() when it began).
const charging = new Map();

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

/**
 * Throws an OutOfMemoryError where `byteLength` bytes more would be over the resource's limit, or
 * over an account charged now.
 */
export function requireRoom(resource, byteLength) {
    const limit = limits.get(resource);
    while (limit !== undefined && bytesIn(resource) + byteLength > limit.bytes) {
        if (!limit.freeOne()) {
            throw new OutOfMemoryError(resource, byteLength, { "limit": limit.bytes, "used": bytesIn(resource) });
        }
    }
    for (const { account, start } of charging.get(resource) ?? []) {
        const used = () => account.used + bytesIn(resource) - start;
        while (used() + byteLength > account.bytes) {
            if (!limit?.freeOne()) {
                throw new OutOfMemoryError(resource, byteLength, { "limit": account.bytes, "used": used() });
            }
        }
    }
}

/** What another instance may use of a resource: `bytes`, and `used` of it so far. */
export class Account {
    used = 0;

    constructor(resource, bytes) {
        this.resource = resource;
        this.bytes = bytes;
    }
}

/**
 * Runs `work()` (it may return a Promise), charging `account` with what its resource gains or
 * loses meanwhile, and refusing an allocation beyond it. What other work allocates there at the
 * same time is charged too: an account is exact where one instance's requests are the only work.
 */
export async function charged(account, work) {
    const entry = { account, "start": bytesIn(account.resource) };
    const set = charging.get(account.resource) ?? new Set();
    charging.set(account.resource, set.add(entry));
    try {
        return await work();
    } finally {
        set.delete(entry);
        if (set.size === 0) {
            charging.delete(account.resource);
        }
        account.used = Math.max(0, account.used + bytesIn(account.resource) - entry.start);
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
