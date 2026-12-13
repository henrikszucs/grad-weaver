// How a kernel of the CPU backends runs a job (jobs.js): on the device's threads (pool.js) when it has several
// and the job is large enough to gain from them, otherwise on the calling thread. Both compute
// the same units with the same code, so the results are the same.

import { JOBS } from "./jobs.js";

// Below this many multiply-adds, waking the threads costs about what they save.
export const THREAD_WORK = 2 ** 20;

// The pools that share every job, however small: tests ask for it (splitEveryJob()), so that
// small cases run on several threads too.
const splitting = new WeakSet();

export function splitEveryJob(pool) {
    splitting.add(pool);
}

// Has the calling thread of a pool that blocks leave every chunk of its jobs to the workers, or
// take its share again (`leave` false): tests make sure that workers compute (untilWorkersCompute()).
export function leaveToWorkers(pool, leave = true) {
    pool.leaveToWorkers = leave;
}

/**
 * Runs a job of `kind` for a kernel of `device`, writing into `output`, and returns `output`; or,
 * where the device's pool waits for its threads asynchronously (pool.js), a Promise of it, which
 * the kernel returns, and the step waits for. Threads take float32 and float64 results, the
 * dtypes of training.
 */
export function runJob(device, kind, job, output) {
    const pool = device?.pool ?? null;
    if (pool !== null && (output instanceof Float32Array || output instanceof Float64Array) && (splitting.has(pool) || JOBS[kind].work(job) >= THREAD_WORK)) {
        const done = pool.run(kind, job, output);
        return done === undefined ? output : done.then(() => output);
    }
    JOBS[kind].run(job, 0, JOBS[kind].units(job), 0);
    return output;
}
