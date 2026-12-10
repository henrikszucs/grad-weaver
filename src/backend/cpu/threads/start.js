// Starting the worker threads of a CPU device's pool (pool.js), and what the runtime allows: shared
// memory and workers at all, and whether the calling thread may block in Atomics.wait while the
// workers compute, or must wait for them asynchronously (a browser page's main thread). Also the
// `workerUrl` option: the module the workers start on.

import { VERSION } from "../../../version.js";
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
 * The module the workers of a pool start on, from the `workerUrl` option of a "js" or "wasm"
 * resource: a URL or the text of one, of the library's own file (dist/gradweaver.mjs); undefined
 * where it is not given (the workers then start on the module that holds the pool). In a browser
 * it may be relative to the page; in Node.js it is a file: URL. Throws a TypeError for anything
 * else.
 */
export function workerUrlOf(given, backend) {
    if (given === undefined) {
        return undefined;
    }
    const invalid = (why) => new TypeError(`The "workerUrl" option of the "${backend}" backend must be the URL of the library's own file (a URL, or its text; dist/gradweaver.mjs), ${why}.`);
    if (!(given instanceof URL) && (typeof given !== "string" || given === "")) {
        throw invalid(`not ${typeof given === "string" ? "\"\"" : String(given)}`);
    }
    let url;
    try {
        url = given instanceof URL ? given : new URL(given, isNode ? undefined : globalThis.location?.href);
    } catch {
        throw invalid(`but "${given}" is not a URL${isNode ? " (in Node.js, a file: URL, as new URL(\"./gradweaver.mjs\", import.meta.url) or url.pathToFileURL(path) give)" : ""}`);
    }
    if (isNode && url.protocol !== "file:") {
        throw invalid(`in Node.js a file: URL (as url.pathToFileURL(path) gives), not "${given}"`);
    }
    return url;
}

// How long a worker may take to start (to load the library and answer), in milliseconds: a
// module that is not the library never answers. Generous, because a busy machine takes long to
// load the unbundled sources into several workers (30 seconds were too few beside a full test
// run).
const START_TIMEOUT = 300000;

// Resolves with the worker's answer to `first` once `receive(handler)` hears it, and rejects
// where it ends first (`died(handler)`), answers as another version, or does not answer in time.
function started(receive, died, url) {
    return new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error(`A thread of the CPU backend did not start within ${START_TIMEOUT / 1000} seconds on ${url}: is that the library's own file (the "workerUrl" option)?`)), START_TIMEOUT);
        const settle = (finish, value) => {
            globalThis.clearTimeout(timer);
            finish(value);
        };
        died((reason) => settle(reject, new Error(`A thread of the CPU backend did not start on ${url}: ${reason}`)));
        receive((message) => {
            if (message?.ready === VERSION) {
                settle(resolve);
            } else {
                settle(reject, new Error(`A thread of the CPU backend started on ${url}, which is ${message?.ready === undefined ? "not GradWeaver" : `GradWeaver ${message.ready}`}, not GradWeaver ${VERSION} as this is (the "workerUrl" option must name this library's own file).`));
            }
        });
    });
}

/**
 * Starts a worker on the module at `url` (pool.js, the bundle it is in, or the `workerUrl`
 * option's) and resolves once it serves `control`, as thread `index` (the calling thread is 0): {
 * post(message), hold(keep), end(), watch(onDeath) }. hold(true) keeps a Node.js process alive
 * while the calling thread waits for the worker asynchronously (which on its own does not); an
 * idle worker does not. watch() has `onDeath(reason)` called once if the worker ends by itself
 * (it exits, or an error of its own ends it), at once if it already has; end() is not a death.
 */
export async function spawn(url, control, index) {
    let ended = false;
    let death = null;
    let onDeath = null;
    const listeners = [];
    const die = (reason) => {
        if (!ended && death === null) {
            death = String(reason);
            listeners.forEach((listener) => listener(death));
            onDeath?.(death);
        }
    };
    const watch = (handler) => {
        onDeath = handler;
        if (death !== null) {
            handler(death);
        }
    };
    const died = (listener) => listeners.push(listener);
    let handle;
    let first;
    if (isNode) {
        const { Worker } = await import(/* webpackIgnore: true */ /* @vite-ignore */ workerModule());
        // No command-line options: those of the main thread (--input-type with -e, say) can keep
        // a worker from starting, and a worker loads only plain JavaScript. The mark is in the
        // worker's own data, not its environment, which processes it starts would inherit.
        const worker = new Worker(url, { "workerData": { [NODE_MARK]: true }, "execArgv": [] });
        worker.on("error", (error) => die(error?.message ?? error));
        worker.on("exit", (code) => die(`it exited (code ${code})`));
        first = started((handler) => worker.once("message", handler), died, url);
        worker.postMessage({ control, index });
        handle = {
            "post": (message) => worker.postMessage(message),
            "hold": (keep) => (keep ? worker.ref() : worker.unref()),
            "end": () => {
                ended = true;
                return worker.terminate();
            },
            watch
        };
        first.then(() => worker.unref(), () => {});
    } else {
        const worker = new Worker(url, { "type": "module", "name": WEB_NAME });
        worker.addEventListener("error", (event) => die(event.message ?? "an error ended it"));
        worker.addEventListener("messageerror", () => die("a message to it could not be read"));
        first = started((handler) => worker.addEventListener("message", (event) => handler(event.data), { "once": true }), died, url);
        worker.postMessage({ control, index });
        handle = {
            "post": (message) => worker.postMessage(message),
            "hold": () => {},
            "end": () => {
                ended = true;
                worker.terminate();
            },
            watch
        };
    }
    try {
        await first;
    } catch (error) {
        handle.end();
        throw error;
    }
    return handle;
}
