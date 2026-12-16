// Polling of a native GPU backend's device between tasks, as FFIs take no callbacks from the
// driver's threads ("vulkan": its timeline semaphore, vulkan/device/commands.js; "cuda": its
// events): on the next turn of the event loop while a wait is young, then every millisecond.

const EAGER_MS = 20;

/**
 * Polls until `check()` gives null: it returns the time (performance.now()) the oldest wait began,
 * or null where nothing is left to wait for; then `done()`.
 */
export function pollWhile(check, done) {
    const step = () => {
        const since = check();
        if (since === null) {
            done();
        } else if (performance.now() - since < EAGER_MS) {
            setImmediate(step);
        } else {
            setTimeout(step, 1);
        }
    };
    step();
}
