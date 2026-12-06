// The pool of threads of a CPU device ("js", "wasm") from its resource's options: `threads` and
// `workerUrl`, checked here for both backends.

import { ThreadPool } from "./pool.js";
import { waitsAsynchronously, workerUrlOf } from "./start.js";
import { poolWorker } from "./worker.js";

/**
 * The pool of a CPU device from its resource options, `{ threads, workerUrl }` (a whole number,
 * default 1; the module its workers start on, default the one that holds this code), or null for
 * one thread. `backend` names the device's backend in errors. Inside a worker of a pool no pool
 * is started, with an error that says why: the workers of an application whose bundler put the
 * library into the application's own file run the application again, which would start pools of
 * its own without end, and the error tells its author, where one thread there would hide it.
 */
export async function poolFromOptions(options, backend) {
    const threads = options?.threads ?? 1;
    if (!Number.isInteger(threads) || threads < 1) {
        throw new TypeError(`The "threads" option of the "${backend}" backend must be a whole number of at least 1, not ${JSON.stringify(threads)}.`);
    }
    const url = workerUrlOf(options?.workerUrl, backend, undefined);
    if (threads === 1) {
        return null;
    }
    if (await poolWorker) {
        throw new Error(`The "${backend}" backend starts no threads inside one of its own: this code runs in a worker thread of a GradWeaver resource. A bundler has put the library into the application's file, so the workers run the application again: give the resource the "workerUrl" option, the URL of the library's own file (dist/gradweaver.mjs), or add resources on the main thread only.`);
    }
    return ThreadPool.create(threads, backend, waitsAsynchronously(), url);
}
