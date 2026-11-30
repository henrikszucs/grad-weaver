// The instances of the "wasm" kernels' modules on each thread of a device's pool. A device shares
// each module it instantiates with its pool's workers once, with its memory, under a key
// (device.js threadKey()); a job names the key, and every thread finds its own instance of the
// module over the same shared memory: the calling thread the device's, a worker one it makes the
// first time a job needs it (from SHARED in backend/js/threads/jobs.js).

import { SHARED } from "../js/threads/jobs.js";

// key -> the exports of this thread's instance
const instances = new Map();

/** The exports of this thread's instance of the module shared under `key`. */
export function exportsOf(key) {
    let exports = instances.get(key);
    if (exports === undefined) {
        const { module, memory } = SHARED.get(key);
        exports = new WebAssembly.Instance(module, { "env": { memory } }).exports;
        instances.set(key, exports);
    }
    return exports;
}

/** Records the calling thread's instance of a module under its key. */
export function addInstance(key, exports) {
    instances.set(key, exports);
}

/** Forgets the instances under these keys (their device is gone, and its pool with it). */
export function removeInstances(keys) {
    for (const key of keys) {
        instances.delete(key);
    }
}
