// The worker threads of a CPU device ("js", "wasm"), which share its heaviest kernels' work: workers
// on shared memory (SharedArrayBuffer), synchronized with Atomics. A job (jobs.js) is posted to
// every worker; then the threads take chunks of its units from a shared counter, so that slower
// cores take fewer, until none are left, and the calling thread waits for the workers. Where it
// may block (Node.js, Deno, Bun, workers) it takes chunks too, then sleeps in Atomics.wait, so
// that steps stay synchronous. Where it may not (a browser page's main thread), it computes
// nothing: it waits in Atomics.waitAsync, run() returns a Promise, and so does a step, so that
// the page's thread is free while the workers compute (start.js waitsAsynchronously()); a
// runtime without waitAsync makes it spin instead, taking chunks.

import { JOBS } from "./jobs.js";
import { canBlock, spawn, waitsAsynchronously, whyNoThreads } from "./start.js";
import { CONTROL_SLOTS, DONE, FAILED, failureOf, MESSAGE_BYTES, NEXT, work, WORKED } from "./worker.js";

/**
 * The pool of a CPU device from its resource options, `{ threads }` (a whole number, default 1),
 * or null for one thread. `backend` names the device's backend in errors.
 */
export async function poolFromOptions(options, backend) {
    const threads = options?.threads ?? 1;
    if (!Number.isInteger(threads) || threads < 1) {
        throw new TypeError(`The "threads" option of the "${backend}" backend must be a whole number of at least 1, not ${JSON.stringify(threads)}.`);
    }
    return threads > 1 ? ThreadPool.create(threads, backend, waitsAsynchronously()) : null;
}

export class ThreadPool {
    // The device's backend, for errors.
    #backend;
    // The keys of the values shared with the workers (share()).
    #shared = new Set();
    #workers;
    #control;
    #blocking = canBlock();
    // True if the calling thread waits asynchronously and computes nothing (see the top).
    #asynchronous;
    // The error that a job waiting asynchronously when the pool was destroyed fails with.
    #ended = null;
    // Scratch shared memory for the arrays of a job that are not on shared memory.
    #scratch = null;
    #used = 0;
    // The jobs run so far, and the chunks of them that workers computed, which tests check.
    #jobs = 0;
    #workerChunks = 0;

    /**
     * A pool in which `threads` threads compute: the calling thread and threads - 1 workers, or,
     * where it waits `asynchronously`, `threads` workers. `backend` names the device's backend in
     * errors.
     */
    static async create(threads, backend = "js", asynchronous = false) {
        const reason = whyNoThreads();
        if (reason !== null) {
            throw new Error(`More than one thread of the "${backend}" backend needs ${reason}.`);
        }
        const control = new SharedArrayBuffer(CONTROL_SLOTS * Int32Array.BYTES_PER_ELEMENT + MESSAGE_BYTES);
        const count = asynchronous ? threads : threads - 1;
        const workers = await Promise.all(Array.from({ "length": count }, (_, index) => spawn(new URL(import.meta.url), control, index + 1)));
        return new ThreadPool(workers, new Int32Array(control, 0, CONTROL_SLOTS), backend, asynchronous);
    }

    constructor(workers, control, backend = "js", asynchronous = false) {
        this.#backend = backend;
        this.#workers = workers;
        this.#control = control;
        this.#asynchronous = asynchronous;
    }

    /** The threads that compute a job: the workers, and the calling thread where it blocks. */
    get threads() {
        return this.#workers.length + (this.#asynchronous ? 0 : 1);
    }

    /**
     * The thread indices that a job's run() can be given, for scratch memory of each thread's own:
     * 0 for the calling thread (which also runs small jobs on its own), 1 and up for the workers.
     */
    get slots() {
        return this.#workers.length + 1;
    }

    /** True if run() returns a Promise, and the calling thread computes nothing (see the top). */
    get asynchronous() {
        return this.#asynchronous;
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
     * Runs a job of `kind` (see jobs.js) on every thread and returns once it is done, or, where the
     * pool waits asynchronously, returns a Promise that resolves then. Typed arrays of the job that
     * are not on shared memory are copied there first; `output`, the array it writes, is copied
     * back if it was not.
     */
    run(kind, job, output) {
        const copies = new Map();
        const message = this.#post(kind, this.#share(job, copies));
        if (this.#asynchronous) {
            return this.#waitAsynchronously(kind, copies, output);
        }
        const control = this.#control;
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
        this.#finish(kind, copies, output, failure);
        return undefined;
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

    /**
     * Ends the workers. A job that the calling thread waits for asynchronously fails, with `error`
     * if one is given (the device's ResourceLostError).
     */
    destroy(error = null) {
        this.#ended = error ?? new Error(`The threads of the "${this.#backend}" backend were ended.`);
        this.#workers.forEach((worker) => worker.end());
        this.#workers = [];
        Atomics.notify(this.#control, DONE);
    }

    // Resets the control block and posts a job (its arrays on shared memory) to every worker:
    // { kind, job, chunk, units }, which work() takes chunks of.
    #post(kind, job) {
        const { grain, units: unitsOf } = JOBS[kind];
        const units = unitsOf(job);
        // About four chunks per thread, of whole grains: threads that finish early take more.
        const chunk = Math.max(grain, Math.ceil(units / (this.threads * 4 * grain)) * grain);
        const control = this.#control;
        Atomics.store(control, NEXT, 0);
        Atomics.store(control, DONE, 0);
        Atomics.store(control, FAILED, 0);
        Atomics.store(control, WORKED, 0);
        const message = { kind, job, chunk, units };
        this.#jobs++;
        for (const worker of this.#workers) {
            worker.post(message);
        }
        return message;
    }

    // Waits for the workers in Atomics.waitAsync, which does not keep a Node.js process alive on its
    // own (hold()), then finishes the job.
    async #waitAsynchronously(kind, copies, output) {
        const control = this.#control;
        const workers = this.#workers;
        workers.forEach((worker) => worker.hold(true));
        try {
            for (let done = Atomics.load(control, DONE); done < workers.length && this.#ended === null; done = Atomics.load(control, DONE)) {
                const result = Atomics.waitAsync(control, DONE, done);
                if (result.async) {
                    await result.value;
                }
            }
        } finally {
            workers.forEach((worker) => worker.hold(false));
        }
        if (this.#ended !== null) {
            throw this.#ended;
        }
        this.#finish(kind, copies, output, null);
    }

    // Counts the workers' chunks, and reports a failure (the calling thread's, or a worker's) or
    // copies the output back.
    #finish(kind, copies, output, failure) {
        const control = this.#control;
        this.#workerChunks += Atomics.load(control, WORKED);
        let error = failure;
        if (error === null && Atomics.load(control, FAILED) !== 0) {
            error = new Error(`A thread of the "${this.#backend}" backend failed in a ${kind} job: ${failureOf(control)}`);
        }
        if (error === null && copies.has(output)) {
            output.set(copies.get(output));
        }
        this.#used = 0;
        if (error !== null) {
            throw error;
        }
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
