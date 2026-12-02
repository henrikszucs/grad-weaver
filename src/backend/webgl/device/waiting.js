// Waiting on a WebGL device: for a fence to pass (reads.js) or programs to compile (programs.js),
// which a page sees only between tasks. Browsers delay a nested setTimeout() by 4 ms or more,
// longer than a training step of a small model takes on a GPU, so a wait first yields through a
// MessageChannel, which adds no delay, and only after a few milliseconds of that through timers,
// so that a long wait does not keep a core busy.

// How long a wait yields without delay, in milliseconds.
const BUSY = 4;

// The channel and the resolvers waiting on it, made the first time they are needed: an open
// port would keep a Node process alive.
let channel = null;
const waiting = [];

// Resolves in a following task, without the delay of a timer.
function nextTask() {
    if (typeof MessageChannel !== "function") {
        return new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (channel === null) {
        channel = new MessageChannel();
        channel.port1.onmessage = () => waiting.shift()?.();
    }
    return new Promise((resolve) => {
        waiting.push(resolve);
        channel.port2.postMessage(null);
    });
}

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
