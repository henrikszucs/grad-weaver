// A thread of a CPU device's pool (pool.js): it computes the jobs it is sent. The pool starts its
// workers on the module that holds this code (pool.js, which imports it, the library's bundle, or
// the file its `workerUrl` option names), and the check at the end, which runs whenever the
// module is loaded, tells such a worker from any other place the library runs in: a mark in a
// Node.js worker's own data, or a web worker's name. Neither reaches a process or a worker that
// the application starts from there.

import { VERSION } from "../../../version.js";
import { JOBS, SHARED } from "./jobs.js";
import { received } from "./wide.js";
// The kernels, which define the kinds of job they share (defineJob()): those of "js", its emitter
// (generated element-wise code), and those of "wasm" and its emitter, which run on the same pool.
import "../../js/kernels/index.js";
import "../../js/emit.js";
import "../../wasm/kernels/index.js";
import "../../wasm/emit.js";

// The mark of a pool's worker: a field of a Node.js worker's workerData, a web worker's name.
export const NODE_MARK = "gradweaverThread";
export const WEB_NAME = "gradweaver-js-thread";

// The slots of a pool's control block, an Int32Array on shared memory: the next chunk to take;
// the serial number of the job the threads may work on (0: none); the workers that are at work
// on it; its chunks that have ended (and one more for each worker that failed, see takePart());
// whether a thread failed; the chunks the workers computed.
export const NEXT = 0;
export const JOB = 1;
export const INSIDE = 2;
export const FINISHED = 3;
export const FAILED = 4;
export const WORKED = 5;
export const CONTROL_SLOTS = 6;
// After them, the message of the first worker that failed: its length in bytes, then its UTF-8.
export const MESSAGE_BYTES = 2048;

/** The message of the failure a worker wrote into a control block (see serve()). */
export function failureOf(control) {
    const length = new Int32Array(control.buffer, CONTROL_SLOTS * 4, 1)[0];
    // A copy: TextDecoder does not read shared memory.
    return new TextDecoder().decode(new Uint8Array(control.buffer, CONTROL_SLOTS * 4 + 4, length).slice());
}

// Writes the message of a failure into a control block, if no other thread has failed first.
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
 * left or a thread has failed. The message is { kind, job, chunk, units }: chunk n holds units
 * [n * chunk, (n + 1) * chunk). Every thread of a pool, the calling one too, runs this, as thread
 * `thread` (the calling one is 0), which a job's run() is told, for memory of its own (scratch
 * memory per thread). Each chunk that ends, computed or failed, is counted in FINISHED, which
 * the calling thread waits for. Returns how many chunks it computed.
 */
export function work(control, { kind, job, chunk, units }, thread, idle = false) {
    // A calling thread that leaves every chunk to the workers (leaveToWorkers() of run.js).
    if (idle) {
        return 0;
    }
    const { run } = JOBS[kind];
    let chunks = 0;
    while (Atomics.load(control, FAILED) === 0) {
        const next = Atomics.add(control, NEXT, 1);
        if (next * chunk >= units) {
            break;
        }
        try {
            run(job, next * chunk, Math.min(units, (next + 1) * chunk), thread);
            chunks++;
        } finally {
            Atomics.add(control, FINISHED, 1);
            Atomics.notify(control, FINISHED);
        }
    }
    return chunks;
}

/**
 * A worker's part in a job (a message with its `serial`): it counts itself in, and works only if
 * the job is still the pool's current one. The calling thread closes a job (JOB) before it looks
 * at INSIDE, so a worker that comes late, after its chunks were all computed, leaves it alone,
 * and one that is at work is waited for.
 */
function takePart(control, message, thread) {
    Atomics.add(control, INSIDE, 1);
    try {
        if (Atomics.load(control, JOB) === message.serial) {
            Atomics.add(control, WORKED, work(control, message, thread));
        }
    } catch (error) {
        writeFailure(control, error);
        // FINISHED changes once more, after FAILED is set: a thread that looked at both in between
        // (the failed chunk counted, the failure not yet written) and then waits on FINISHED alone
        // would otherwise miss this wake-up, and wait for a chunk that no thread takes any more.
        Atomics.add(control, FINISHED, 1);
        Atomics.notify(control, FINISHED);
    } finally {
        Atomics.sub(control, INSIDE, 1);
        Atomics.notify(control, INSIDE);
    }
}

// Serves the pool: the first message is its control block, which the thread answers with the
// library's version (the pool checks that its workers run its own); then each message is a value
// to keep ({ share: [key, value] }, see SHARED in jobs.js) or a job.
function serve(listen, reply) {
    let control = null;
    let thread = 0;
    listen((message) => {
        if (message.control) {
            control = new Int32Array(message.control, 0, CONTROL_SLOTS);
            thread = message.index;
            reply({ "ready": VERSION });
        } else if (message.share) {
            SHARED.set(...message.share);
        } else {
            takePart(control, { ...message, "job": received(message.job) }, thread);
        }
    });
}

// True for a web worker that a pool started.
const webWorker = () => typeof WorkerGlobalScope === "function" && globalThis.name === WEB_NAME;

// Node's worker module. Taken without loading anything where Node can (process.getBuiltinModule):
// a worker that is ended right after it loaded the library then has no import under way.
function nodeWorkers() {
    const builtin = process.getBuiltinModule?.(workerModule());
    return builtin ? Promise.resolve(builtin) : import(/* webpackIgnore: true */ /* @vite-ignore */ workerModule());
}

/**
 * Resolves to true where this module runs in a worker of a pool, which then serves it. (A
 * runtime without worker threads is none.)
 */
export const poolWorker = isNode
    ? nodeWorkers().then(({ isMainThread, parentPort, workerData }) => {
        if (isMainThread || parentPort === null || workerData?.[NODE_MARK] !== true) {
            return false;
        }
        serve((handler) => parentPort.on("message", handler), (message) => parentPort.postMessage(message));
        return true;
    }, () => false)
    : Promise.resolve(webWorker());

if (!isNode && webWorker()) {
    serve((handler) => globalThis.addEventListener("message", (event) => handler(event.data)), (message) => globalThis.postMessage(message));
}
