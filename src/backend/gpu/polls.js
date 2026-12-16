// Polling of a native GPU backend's device between tasks, as FFIs take no callbacks from the
// driver's threads ("vulkan": its timeline semaphore, vulkan/device/commands.js; "cuda": its
// events, cuda/device/stream.js): on each turn of the event loop while a wait is young, then
// every millisecond. A timer of a millisecond waits for the system's timer, about 15.6 ms on
// Windows: a wait that outlives the eager polling ended that much later (ResNet-50's prediction
// on "cuda", 24 ms of GPU work, took 31.5 ms). So a poller is eager for as long as its last wait
// took, twice over, within EAGER_MS and MOST_EAGER_MS: work that repeats (training steps,
// predictions) is answered at once, and only a wait longer than any before falls back to timers.

const EAGER_MS = 20;
const MOST_EAGER_MS = 1000;

export class Poller {
    #last = 0;
    #active = false;

    /**
     * Polls until `check()` gives null; it gives the time (performance.now()) the oldest wait began,
     * or null where nothing is left to wait for. Does nothing where it polls already.
     */
    poll(check) {
        if (this.#active) {
            return;
        }
        this.#active = true;
        let oldest = null;
        const step = () => {
            const since = check();
            if (since === null) {
                this.#active = false;
                if (oldest !== null) {
                    this.#last = performance.now() - oldest;
                }
                return;
            }
            oldest ??= since;
            const eager = Math.min(MOST_EAGER_MS, Math.max(EAGER_MS, 2 * this.#last));
            if (performance.now() - since < eager) {
                setImmediate(step);
            } else {
                setTimeout(step, 1);
            }
        };
        step();
    }
}
