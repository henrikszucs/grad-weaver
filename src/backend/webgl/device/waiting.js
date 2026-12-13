// Waiting on a WebGL device: for a fence to pass (reads.js) or programs to compile (programs.js),
// which a page sees only between tasks. Browsers delay a nested setTimeout() by 4 ms or more,
// longer than a training step of a small model takes on a GPU, so a wait first yields through a
// MessageChannel (gpu/tasks.js), which adds no delay, and only after a few milliseconds of that
// through timers, so that a long wait does not keep a core busy.

import { nextTask } from "../../gpu/tasks.js";

// How long a wait yields without delay, in milliseconds.
const BUSY = 4;

/**
 * Resolves once `done()` is true, looking between tasks: without delay for the first BUSY
 * milliseconds, then every `interval` milliseconds. Rejects with what `failed()` returns, where it
 * returns an error.
 */
export async function waitFor(done, failed = () => null, interval = 1) {
    const start = performance.now();
    while (!done()) {
        const error = failed();
        if (error) {
            throw error;
        }
        await (performance.now() - start < BUSY ? nextTask() : new Promise((resolve) => setTimeout(resolve, interval)));
    }
}
