// The worker threads of a CPU device ("js", "wasm"), which share its heaviest kernels' work: workers
// on shared memory (SharedArrayBuffer), synchronized with Atomics. A job (jobs.js) is posted to
// every worker; then the threads take chunks of its units from a shared counter, so that slower
// cores take fewer, until none are left, and the calling thread waits until every chunk has ended
// and no worker is at work on the job any more. Where it may block (Node.js, Deno, Bun, workers)
// it takes chunks too, then sleeps in Atomics.wait, so that steps stay synchronous. Where it may
// not (a browser page's main thread), it computes nothing: it waits in Atomics.waitAsync, run()
// returns a Promise, and so does a step, so that the page's thread is free while the workers
// compute (start.js waitsAsynchronously()); a runtime without waitAsync makes it spin instead,
// taking chunks.
//
// A worker that ends by itself (it exits, or an error of its own ends it) fails the pool: whoever
// waits for a job asynchronously fails with it, and so does every later job. (A thread that
// blocks hears of it only once it is back in its event loop; a job does not wait for a worker
// that never came to it, so it does not hang on one that ended before.)

import { JOBS } from "./jobs.js";
import { JobScratch } from "./scratch.js";
import { canBlock, spawn, whyNoThreads } from "./start.js";
import { posted } from "./wide.js";
import { CONTROL_SLOTS, FAILED, failureOf, FINISHED, INSIDE, JOB, MESSAGE_BYTES, NEXT, work, WORKED } from "./worker.js";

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
    // The error that the pool's jobs fail with once it was destroyed, or a worker ended by itself.
    #ended = null;
    // Shared memory for the arrays of a job that are not on shared memory.
    #scratch = new JobScratch();
    // Jobs run, chunks workers computed (tests check both), and run.js leaveToWorkers() of tests.
    #jobs = 0;
    #workerChunks = 0;
    leaveToWorkers = false;

    /**
     * A pool in which `threads` threads compute: the calling thread and threads - 1 workers, or,
     * where it waits `asynchronously`, `threads` workers, started on the module at `url`.
     * `backend` names the device's backend in errors.
     */
    static async create(threads, backend = "js", asynchronous = false, url = new URL(import.meta.url)) {
        const reason = whyNoThreads();
        if (reason !== null) {
            throw new Error(`More than one thread of the "${backend}" backend needs ${reason}.`);
        }
        const control = new SharedArrayBuffer(CONTROL_SLOTS * Int32Array.BYTES_PER_ELEMENT + MESSAGE_BYTES);
        const count = asynchronous ? threads : threads - 1;
        const starting = await Promise.allSettled(Array.from({ "length": count }, (_, index) => spawn(url, control, index + 1)));
        const failed = starting.find((each) => each.status === "rejected");
        if (failed !== undefined) {
            // The workers that did start go with the one that did not.
            starting.forEach((each) => each.value?.end());
            throw failed.reason;
        }
        return new ThreadPool(starting.map((each) => each.value), new Int32Array(control, 0, CONTROL_SLOTS), backend, asynchronous);
    }

    constructor(workers, control, backend = "js", asynchronous = false) {
        this.#backend = backend;
        this.#workers = workers;
        this.#control = control;
        this.#asynchronous = asynchronous;
        workers.forEach((worker) => worker.watch((reason) => this.#lose(reason)));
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
     * back if it was not. Throws (or rejects) once the pool has ended.
     */
    run(kind, job, output) {
        if (this.#ended !== null) {
            if (this.#asynchronous) {
                return Promise.reject(this.#ended);
            }
            throw this.#ended;
        }
        const copies = new Map();
        const message = this.#post(kind, this.#scratch.share(job, copies));
        const chunks = Math.ceil(message.units / message.chunk);
        if (this.#asynchronous) {
            return this.#waitAsynchronously(kind, chunks, copies, output);
        }
        const control = this.#control;
        let failure = null;
        try {
            work(control, message, 0, this.leaveToWorkers);
        } catch (error) {
            failure = error;
            // The workers take no more chunks.
            Atomics.compareExchange(control, FAILED, 0, 2);
        }
        // The workers write into the job's arrays: those at work on it are waited for in any case.
        for (let finished = Atomics.load(control, FINISHED); finished < chunks && Atomics.load(control, FAILED) === 0; finished = Atomics.load(control, FINISHED)) {
            if (this.#blocking) {
                Atomics.wait(control, FINISHED, finished);
            }
        }
        Atomics.store(control, JOB, 0);
        for (let inside = Atomics.load(control, INSIDE); inside > 0; inside = Atomics.load(control, INSIDE)) {
            if (this.#blocking) {
                Atomics.wait(control, INSIDE, inside);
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
     * Ends the workers. A job that the calling thread waits for asynchronously fails, and so does
     * every later one, with `error` if one is given (the device's ResourceLostError).
     */
    destroy(error = null) {
        this.#ended ??= error ?? new Error(`The threads of the "${this.#backend}" backend were ended.`);
        this.#workers.forEach((worker) => worker.end());
        this.#workers = [];
        Atomics.notify(this.#control, FINISHED);
        Atomics.notify(this.#control, INSIDE);
    }

    // A worker ended by itself: the pool has ended, and its other workers go too. Its threads
    // stay counted, as the resource was made with them.
    #lose(reason) {
        if (this.#ended !== null) {
            return;
        }
        this.#ended = new Error(`A thread of the "${this.#backend}" backend ended, and its resource's threads with it: ${reason}. Remove the resource and add it again.`);
        this.#workers.forEach((worker) => worker.end());
        Atomics.notify(this.#control, FINISHED);
        Atomics.notify(this.#control, INSIDE);
    }

    // Resets the control block, opens the job and posts it (its arrays on shared memory, those of
    // 4 GiB as their parts: wide.js) to every worker: { kind, job, chunk, units, serial }.
    #post(kind, job) {
        const { grain, units: unitsOf } = JOBS[kind];
        const units = unitsOf(job);
        // About four chunks per thread, of whole grains: threads that finish early take more.
        const chunk = Math.max(grain, Math.ceil(units / (this.threads * 4 * grain)) * grain);
        const control = this.#control;
        for (const slot of [NEXT, FINISHED, FAILED, WORKED]) {
            Atomics.store(control, slot, 0);
        }
        this.#jobs++;
        // Never 0, which is no job.
        const serial = (this.#jobs % 0x7fffffff) + 1;
        Atomics.store(control, JOB, serial);
        const message = { kind, job, chunk, units, serial };
        const sent = { ...message, "job": posted(job) };
        this.#workers.forEach((worker) => worker.post(sent));
        return message;
    }

    // Waits in Atomics.waitAsync (which does not keep a Node.js process alive on its own: hold())
    // until every chunk has ended and no worker is at work on the job, then finishes it; fails
    // once the pool has ended.
    async #waitAsynchronously(kind, chunks, copies, output) {
        const control = this.#control;
        const workers = this.#workers;
        const until = async (slot, done) => {
            for (let value = Atomics.load(control, slot); !done(value) && this.#ended === null; value = Atomics.load(control, slot)) {
                const result = Atomics.waitAsync(control, slot, value);
                if (result.async) {
                    await result.value;
                }
            }
        };
        workers.forEach((worker) => worker.hold(true));
        try {
            await until(FINISHED, (finished) => finished >= chunks || Atomics.load(control, FAILED) !== 0);
            Atomics.store(control, JOB, 0);
            await until(INSIDE, (inside) => inside <= 0);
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
        this.#scratch.release();
        if (error !== null) {
            throw error;
        }
    }
}
