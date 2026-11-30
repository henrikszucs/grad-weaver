// A thread of a CPU device's pool (pool.js): it computes the jobs it is sent. The pool starts its
// workers on the module that holds this code (pool.js, which imports it, or the library's bundle),
// and the check at the end, which runs whenever the module is loaded, tells such a worker from
// any other place the library runs in: a mark in a Node.js worker's environment, or a web
// worker's name.

import { JOBS, SHARED } from "./jobs.js";
// The kernels, which define the kinds of job they share (defineJob()): those of "js", and those of
// "wasm", which runs on the same pool.
import "../kernels/index.js";
import "../../wasm/kernels/index.js";

export const NODE_MARK = "GRADWEAVER_JS_THREAD";
export const WEB_NAME = "gradweaver-js-thread";

// The slots of a pool's control block, an Int32Array on shared memory: the next chunk to take,
// the workers done with the job, whether one failed, and the chunks the workers computed.
export const NEXT = 0;
export const DONE = 1;
export const FAILED = 2;
export const WORKED = 3;

// Node.js and Bun, which have worker_threads (Deno, which may have `process` too, uses web workers).
export const isNode = typeof process === "object" && typeof process.versions?.node === "string" && typeof Deno === "undefined";

// The name of Node's worker module, put together when this runs, so that neither a bundler nor the
// minifier sees a fixed module name (a browser bundle must not try to include it).
export const workerModule = () => ["node:worker", "threads"].join("_");

/**
 * Computes chunks of a job, taking the next from the control block's counter, until none are
 * left. The message is { kind, job, chunk, units }: chunk n holds units [n * chunk, (n + 1) *
 * chunk). Every thread of a pool, the calling one too, runs this. Returns how many chunks it
 * computed.
 */
export function work(control, { kind, job, chunk, units }) {
    const { run } = JOBS[kind];
    let chunks = 0;
    for (let next = Atomics.add(control, NEXT, 1); next * chunk < units; next = Atomics.add(control, NEXT, 1)) {
        run(job, next * chunk, Math.min(units, (next + 1) * chunk));
        chunks++;
    }
    return chunks;
}

// Serves the pool: the first message is its control block, then each message is a value to keep
// ({ share: [key, value] }, see SHARED in jobs.js) or a job, after which the thread counts itself
// done (and says if it failed).
function serve(listen, reply) {
    let control = null;
    listen((message) => {
        if (message.control) {
            control = new Int32Array(message.control);
            reply("ready");
            return;
        }
        if (message.share) {
            SHARED.set(...message.share);
            return;
        }
        try {
            Atomics.add(control, WORKED, work(control, message));
        } catch {
            Atomics.store(control, FAILED, 1);
        } finally {
            Atomics.add(control, DONE, 1);
            Atomics.notify(control, DONE);
        }
    });
}

if (isNode && process.env[NODE_MARK] === "1") {
    import(/* webpackIgnore: true */ /* @vite-ignore */ workerModule()).then(({ parentPort }) => {
        serve((handler) => parentPort.on("message", handler), (message) => parentPort.postMessage(message));
    });
} else if (!isNode && typeof WorkerGlobalScope === "function" && globalThis.name === WEB_NAME) {
    serve((handler) => globalThis.addEventListener("message", (event) => handler(event.data)), (message) => globalThis.postMessage(message));
}
