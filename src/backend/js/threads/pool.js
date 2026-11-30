// The worker threads of a CPU device ("js", "wasm"), which share its heaviest kernels' work: workers
// on shared memory (SharedArrayBuffer), synchronized with Atomics, so that steps stay synchronous.
// A job (jobs.js) is posted to every worker; then the calling thread and the workers take chunks
// of its units from a shared counter, so that slower cores take fewer, until none are left, and
// the calling thread waits for the workers. It sleeps in Atomics.wait where it may (Node.js,
// Deno, Bun, workers) and spins on a browser page's main thread, which may not.

import { JOBS } from "./jobs.js";
import { CONTROL_SLOTS, DONE, FAILED, failureOf, isNode, MESSAGE_BYTES, NEXT, NODE_MARK, WEB_NAME, work, WORKED, workerModule } from "./worker.js";

// True if this thread may block in Atomics.wait. (A mismatched value returns at once where waiting
// is allowed; a browser's main thread throws.)
function canBlock() {
    try {
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 1, 0);
        return true;
    } catch {
        return false;
    }
}

/**
 * The pool of a CPU device from its resource options, `{ threads }` (a whole number, default 1),
 * or null for one thread. `backend` names the device's backend in errors.
 */
export async function poolFromOptions(options, backend) {
    const threads = options?.threads ?? 1;
    if (!Number.isInteger(threads) || threads < 1) {
        throw new TypeError(`The "threads" option of the "${backend}" backend must be a whole number of at least 1, not ${JSON.stringify(threads)}.`);
    }
    return threads > 1 ? ThreadPool.create(threads - 1, backend) : null;
}

/** Why this runtime cannot run a CPU device on several threads, or null if it can. */
export function whyNoThreads() {
    if (typeof SharedArrayBuffer !== "function" || globalThis.crossOriginIsolated === false) {
        return "SharedArrayBuffer, which a browser gives only to pages that are cross-origin isolated (by the Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers)";
    }
    if (!isNode && typeof Worker !== "function") {
        return "workers, which this runtime does not have";
    }
    return null;
}

// Starts a worker on this module (or the bundle it is in) and resolves once it serves
// `control`, as thread `index` (the calling thread is 0): { post(message), end() }.
async function spawn(control, index) {
    const url = new URL(import.meta.url);
    if (isNode) {
        const { Worker } = await import(/* webpackIgnore: true */ /* @vite-ignore */ workerModule());
        // No command-line options: those of the main thread (--input-type with -e, say) can keep
        // a worker from starting, and a worker loads only plain JavaScript.
        const worker = new Worker(url, { "env": { ...process.env, [NODE_MARK]: "1" }, "execArgv": [] });
        await new Promise((resolve, reject) => {
            worker.once("message", resolve);
            worker.once("error", reject);
            worker.postMessage({ control, index });
        });
        // An idle worker does not keep the process alive.
        worker.unref();
        return { "post": (message) => worker.postMessage(message), "end": () => worker.terminate() };
    }
    const worker = new Worker(url, { "type": "module", "name": WEB_NAME });
    await new Promise((resolve, reject) => {
        worker.addEventListener("message", resolve, { "once": true });
        worker.addEventListener("error", (event) => reject(new Error(`A thread of the CPU backend did not start: ${event.message}`)), { "once": true });
        worker.postMessage({ control, index });
    });
    return { "post": (message) => worker.postMessage(message), "end": () => worker.terminate() };
}

export class ThreadPool {
    // The device's backend, for errors.
    #backend;
    // The keys of the values shared with the workers (share()).
    #shared = new Set();
    #workers;
    #control;
    #blocking = canBlock();
    // Scratch shared memory for the arrays of a job that are not on shared memory.
    #scratch = null;
    #used = 0;
    // The jobs run so far, and the chunks of them that workers computed, which tests check.
    #jobs = 0;
    #workerChunks = 0;

    /**
     * A pool of `count` workers: with the calling thread, count + 1 threads. `backend` names the
     * device's backend in errors.
     */
    static async create(count, backend = "js") {
        const reason = whyNoThreads();
        if (reason !== null) {
            throw new Error(`More than one thread of the "${backend}" backend needs ${reason}.`);
        }
        const control = new SharedArrayBuffer(CONTROL_SLOTS * Int32Array.BYTES_PER_ELEMENT + MESSAGE_BYTES);
        const workers = await Promise.all(Array.from({ "length": count }, (_, index) => spawn(control, index + 1)));
        return new ThreadPool(workers, new Int32Array(control, 0, CONTROL_SLOTS), backend);
    }

    constructor(workers, control, backend = "js") {
        this.#backend = backend;
        this.#workers = workers;
        this.#control = control;
    }

    /** The threads that compute a job: the workers and the calling thread. */
    get threads() {
        return this.#workers.length + 1;
    }

    /** How many jobs the pool has run. */
    get jobs() {
        return this.#jobs;
    }

    /** How many chunks of those jobs the workers computed (the calling thread computes the rest). */
    get workerChunks() {
        return this.#workerChunks;
    }

    /**
     * Runs a job of `kind` (see jobs.js) on every thread and returns once it is done. Typed arrays
     * of the job that are not on shared memory are copied there first; `output`, the array it
     * writes, is copied back if it was not.
     */
    run(kind, job, output) {
        const copies = new Map();
        const posted = this.#share(job, copies);
        const { grain, units: unitsOf } = JOBS[kind];
        const units = unitsOf(posted);
        // About four chunks per thread, of whole grains: threads that finish early take more.
        const chunk = Math.max(grain, Math.ceil(units / (this.threads * 4 * grain)) * grain);
        const control = this.#control;
        Atomics.store(control, NEXT, 0);
        Atomics.store(control, DONE, 0);
        Atomics.store(control, FAILED, 0);
        Atomics.store(control, WORKED, 0);
        const message = { kind, "job": posted, chunk, units };
        this.#jobs++;
        for (const worker of this.#workers) {
            worker.post(message);
        }
        let failure = null;
        try {
            work(control, message, 0);
        } catch (error) {
            failure = error;
        }
        // The workers write into the job's arrays: they are waited for in any case.
        for (let done = Atomics.load(control, DONE); done < this.#workers.length; done = Atomics.load(control, DONE)) {
            if (this.#blocking) {
                Atomics.wait(control, DONE, done);
            }
        }
        this.#workerChunks += Atomics.load(control, WORKED);
        if (failure === null && Atomics.load(control, FAILED) !== 0) {
            failure = new Error(`A thread of the "${this.#backend}" backend failed in a ${kind} job: ${failureOf(control)}`);
        }
        if (failure === null && copies.has(output)) {
            output.set(copies.get(output));
        }
        this.#used = 0;
        if (failure !== null) {
            throw failure;
        }
    }

    /**
     * Gives every worker a value to keep under `key` (SHARED in jobs.js), for jobs that need it,
     * rather than posting it with each of them: the "wasm" device's memory and modules, generated
     * code (emit.js). A key is shared once. Messages to a worker arrive in order, so the jobs
     * posted afterwards find it.
     */
    share(key, value) {
        if (this.#shared.has(key)) {
            return;
        }
        this.#shared.add(key);
        for (const worker of this.#workers) {
            worker.post({ "share": [key, value] });
        }
    }

    /** Ends the workers. */
    destroy() {
        this.#workers.forEach((worker) => worker.end());
        this.#workers = [];
    }

    // The job with each typed array that is not on shared memory replaced by a copy that is.
    #share(value, copies) {
        if (ArrayBuffer.isView(value)) {
            if (value.buffer instanceof SharedArrayBuffer) {
                return value;
            }
            if (!copies.has(value)) {
                copies.set(value, this.#copy(value));
            }
            return copies.get(value);
        }
        if (value === null || typeof value !== "object" || Array.isArray(value)) {
            return value;
        }
        return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, this.#share(item, copies)]));
    }

    // A copy of `array` in the scratch memory, which grows when it is too small (arrays already in
    // the old one keep it alive until the job ends).
    #copy(array) {
        let offset = Math.ceil(this.#used / 8) * 8;
        if (this.#scratch === null || offset + array.byteLength > this.#scratch.byteLength) {
            this.#scratch = new SharedArrayBuffer(Math.max(array.byteLength, 2 * (this.#scratch?.byteLength ?? 0), 1 << 20));
            offset = 0;
        }
        const copy = new array.constructor(this.#scratch, offset, array.length);
        copy.set(array);
        this.#used = offset + array.byteLength;
        return copy;
    }
}
