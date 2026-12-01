// Starting the worker threads of a CPU device's pool (pool.js), and what the runtime allows: shared
// memory and workers at all, and whether the calling thread may block in Atomics.wait while the
// workers compute, or must wait for them asynchronously (a browser page's main thread).

import { isNode, NODE_MARK, WEB_NAME, workerModule } from "./worker.js";

// True if this thread may block in Atomics.wait. (A mismatched value returns at once where waiting
// is allowed; a browser's main thread throws.)
export function canBlock() {
    try {
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 1, 0);
        return true;
    } catch {
        return false;
    }
}

// How the pools made from now on wait for their workers, if set: see waitsAsynchronously().
let waiting = null;

/**
 * Makes the pools made from now on wait for their workers "async" or "block", or as their thread
 * allows (null). Not public: tests use it to run asynchronous steps where a thread may block.
 */
export function setWaiting(mode) {
    waiting = mode;
}

/**
 * True if a pool made now waits for its workers asynchronously (Atomics.waitAsync), and its steps
 * return Promises: where its thread may not block (a browser page's main thread) and the runtime
 * has Atomics.waitAsync. Elsewhere it blocks in Atomics.wait, and a runtime without waitAsync makes
 * a page's main thread spin.
 */
export function waitsAsynchronously() {
    if (waiting !== null) {
        return waiting === "async";
    }
    return typeof Atomics.waitAsync === "function" && !canBlock();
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

/**
 * Starts a worker on the module at `url` (pool.js, or the bundle it is in) and resolves once it
 * serves `control`, as thread `index` (the calling thread is 0): { post(message), hold(keep),
 * end() }. hold(true) keeps a Node.js process alive while the calling thread waits for the worker
 * asynchronously (which on its own does not); an idle worker does not.
 */
export async function spawn(url, control, index) {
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
        worker.unref();
        return {
            "post": (message) => worker.postMessage(message),
            "hold": (keep) => (keep ? worker.ref() : worker.unref()),
            "end": () => worker.terminate()
        };
    }
    const worker = new Worker(url, { "type": "module", "name": WEB_NAME });
    await new Promise((resolve, reject) => {
        worker.addEventListener("message", resolve, { "once": true });
        worker.addEventListener("error", (event) => reject(new Error(`A thread of the CPU backend did not start: ${event.message}`)), { "once": true });
        worker.postMessage({ control, index });
    });
    return { "post": (message) => worker.postMessage(message), "hold": () => {}, "end": () => worker.terminate() };
}
