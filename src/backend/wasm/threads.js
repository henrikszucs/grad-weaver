// The instances of the "wasm" kernels' modules on each thread of a device's pool. A device shares
// each module it instantiates with its pool's workers once, with its memory, under a key
// (device.js instanceKey()); a job names the key, and every thread finds its own instance of the
// module over the same shared memory: the calling thread the device's, a worker one it makes the
// first time a job needs it (from SHARED in backend/cpu/threads/jobs.js).

import { SHARED } from "../cpu/threads/jobs.js";
import { IMPORTS } from "./elementwise-text.js";

// key -> { exports, memory } of this thread's instance
const instances = new Map();

/**
 * Makes this thread's instance of `module` over `memory` (which it imports as "env" "memory",
 * with the functions of Math that generated code calls, elementwise-text.js IMPORTS), and records
 * it under `key`: the calling thread's, when a device first needs a module (device.js
 * instanceKey()), and a worker's (instanceOf()).
 */
export function addInstance(key, module, memory) {
    const instance = { "exports": new WebAssembly.Instance(module, { ...IMPORTS, "env": { memory } }).exports, memory };
    instances.set(key, instance);
    return instance;
}

// This thread's instance of the module shared under `key`: a worker makes its own on first use,
// from what the pool shared.
function instanceOf(key) {
    const instance = instances.get(key);
    if (instance !== undefined) {
        return instance;
    }
    const { module, memory } = SHARED.get(key);
    return addInstance(key, module, memory);
}

/** The exports of this thread's instance of the module shared under `key`. */
export function exportsOf(key) {
    return instanceOf(key).exports;
}

/**
 * The device's memory as this thread sees it, for JavaScript that reads and writes it alongside
 * the module's functions, covering at least `bytes` (the memory's size when the job was posted).
 * A shared memory that another thread grew can still show a worker its old buffer, until the
 * engine has told the worker (V8 does so between tasks): grow(0) gives it the current one.
 */
export function bufferOf(key, bytes) {
    const { memory } = instanceOf(key);
    if (memory.buffer.byteLength < bytes) {
        memory.grow(0);
    }
    if (memory.buffer.byteLength < bytes) {
        throw new Error(`A thread sees ${memory.buffer.byteLength} bytes of a memory of ${bytes}.`);
    }
    return memory.buffer;
}

/** Forgets the instances under these keys (their device is gone, and its pool with it). */
export function removeInstances(keys) {
    for (const key of keys) {
        instances.delete(key);
    }
}
