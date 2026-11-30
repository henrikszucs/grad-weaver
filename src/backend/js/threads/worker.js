// A thread of a CPU device's pool (pool.js): it computes the jobs it is sent. The pool starts its
// workers on the module that holds this code (pool.js, which imports it, or the library's bundle),
// and the check at the end, which runs whenever the module is loaded, tells such a worker from
// any other place the library runs in: a mark in a Node.js worker's environment, or a web
// worker's name.

import { JOBS, SHARED } from "./jobs.js";
// The kernels, which define the kinds of job they share (defineJob()): those of "js", its emitter
// (generated element-wise code), and those of "wasm", which runs on the same pool.
import "../kernels/index.js";
import "../emit.js";
import "../../wasm/kernels/index.js";

export const NODE_MARK = "GRADWEAVER_JS_THREAD";
export const WEB_NAME = "gradweaver-js-thread";

// The slots of a pool's control block, an Int32Array on shared memory: the next chunk to take,
// the workers done with the job, whether one failed, and the chunks the workers computed.
export const NEXT = 0;
export const DONE = 1;
export const FAILED = 2;
export const WORKED = 3;
export const CONTROL_SLOTS = 4;
// After them, the message of the first worker that failed: its length in bytes, then its UTF-8.
export const MESSAGE_BYTES = 2048;

/** The message of the failure a worker wrote into a control block (see serve()). */
export function failureOf(control) {
    const length = new Int32Array(control.buffer, CONTROL_SLOTS * 4, 1)[0];
    // A copy: TextDecoder does not read shared memory.
    return new TextDecoder().decode(new Uint8Array(control.buffer, CONTROL_SLOTS * 4 + 4, length).slice());
}

// Writes the message of a failure into a control block, if no other worker has failed first.
function writeFailure(control, error) {
    if (Atomics.compareExchange(control, FAILED, 0, 1) !== 0) {
        return;
    }
    const bytes = new TextEncoder().encode(String(error?.stack ?? error)).subarray(0, MESSAGE_BYTES - 4);
    new Uint8Array(control.buffer, CONTROL_SLOTS * 4 + 4, bytes.length).set(bytes);
    new Int32Array(control.buffer, CONTROL_SLOTS * 4, 1)[0] = bytes.length;
}

// Node.js and Bun, which have worker_threads (Deno, which may have `process` too, uses web workers).
export const isNode = typeof process === "object" && typeof process.versions?.node === "string" && typeof Deno === "undefined";

// The name of Node's worker module, put together when this runs, so that neither a bundler nor the
// minifier sees a fixed module name (a browser bundle must not try to include it).
export const workerModule = () => ["node:worker", "threads"].join("_");

/**
 * Computes chunks of a job, taking the next from the control block's counter, until none are
 * left. The message is { kind, job, chunk, units }: chunk n holds units [n * chunk, (n + 1) *
 * chunk). Every thread of a pool, the calling one too, runs this, as thread `thread` (the calling
 * one is 0), which a job's run() is told, for memory of its own (scratch memory per thread).
 * Returns how many chunks it computed.
 */
export function work(control, { kind, job, chunk, units }, thread) {
    const { run } = JOBS[kind];
    let chunks = 0;
    for (let next = Atomics.add(control, NEXT, 1); next * chunk < units; next = Atomics.add(control, NEXT, 1)) {
        run(job, next * chunk, Math.min(units, (next + 1) * chunk), thread);
        chunks++;
    }
    return chunks;
}

// Serves the pool: the first message is its control block, then each message is a value to keep
// ({ share: [key, value] }, see SHARED in jobs.js) or a job, after which the thread counts itself
// done (and says if it failed).
function serve(listen, reply) {
    let control = null;
    let thread = 0;
    listen((message) => {
        if (message.control) {
            control = new Int32Array(message.control, 0, CONTROL_SLOTS);
            thread = message.index;
            reply("ready");
            return;
        }
        if (message.share) {
            SHARED.set(...message.share);
            return;
        }
        try {
            Atomics.add(control, WORKED, work(control, message, thread));
        } catch (error) {
            writeFailure(control, error);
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
