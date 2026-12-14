// The options of gw.backend.offerResources() (peer.js), checked: `memory`, an account per offered
// resource (core/memory-limit.js); `cacheMemory`, the bytes of samples a replica may keep
// (rows.js); `loaders`, the loaders the other instance may name.

import { getResource } from "../../backend/registry.js";
import { Account } from "../../core/memory-limit.js";
import { requireOptions } from "../../core/options.js";
import { bytesOf } from "../../data/memory-size.js";

// The accounts of the offered resources, of `memory` (a size for every one, or sizes by resource
// id; else no limit): resource id -> Account, which also tells the other side what it uses. A
// "js" resource then keeps a model's variables in its buffers, so that they are counted.
export function accountsOf(memory = Infinity, resources) {
    const bySize = typeof memory === "number" || typeof memory === "string";
    if (!bySize && (memory === null || typeof memory !== "object" || Array.isArray(memory))) {
        throw new TypeError("The \"memory\" of offerResources() is a size for each resource, or sizes by resource id.");
    }
    const sizes = new Map(bySize ? resources.map((id) => [id, memory]) : Object.entries(memory));
    for (const id of sizes.keys()) {
        if (!resources.includes(id)) {
            throw new RangeError(`The "memory" of offerResources() names resource "${id}", which it does not offer.`);
        }
    }
    return new Map(resources.map((id) => {
        const { device } = getResource(id);
        if ("holdsVariables" in device) {
            device.holdsVariables = true;
        }
        const size = sizes.get(id) ?? Infinity;
        return [id, new Account(id, size === Infinity ? Infinity : bytesOf(size, `The "memory" of offerResources() for "${id}"`))];
    }));
}

// The bytes the other instance's samples may take here (`cacheMemory`: a size, or { host }), per
// replica: no limit without one.
export function cacheOf(cacheMemory) {
    if (cacheMemory === undefined) {
        return Infinity;
    }
    const isObject = cacheMemory !== null && typeof cacheMemory === "object" && !Array.isArray(cacheMemory);
    return bytesOf(isObject ? requireOptions(cacheMemory, ["host"], "The \"cacheMemory\" of offerResources()").host ?? 0 : cacheMemory, "The \"cacheMemory\" of offerResources()");
}

// The loaders the other instance may name (`loaders`: name -> async (definition) => sample).
export function loadersOf(loaders = {}) {
    if (loaders === null || typeof loaders !== "object" || Array.isArray(loaders) || !Object.values(loaders).every((loader) => typeof loader === "function")) {
        throw new TypeError("The \"loaders\" of offerResources() are loader functions by name: { name: async (definition) => ({ x, y }) }.");
    }
    return new Map(Object.entries(loaders));
}
