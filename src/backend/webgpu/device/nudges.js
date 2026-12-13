// Keeps a device's queue moving while its reads wait (index.js submit()). Firefox answers a
// buffer's mapAsync() when its GPU process next looks at the device: at once after a submit, else
// some 100 ms later, so that a read that waits alone (predict(), a callback after every batch)
// took 100 ms where the work took 1; Chrome too answers sooner when nudged. While a read waits, an
// empty submit every GAP milliseconds for the first BUSY milliseconds, looking in every task, then
// one every NUDGE_EVERY_MS, has it answered soon after the GPU is done. The first ones wait through
// a MessageChannel (gpu/tasks.js), not a timer: browsers delay a timer by 1 to 4 ms, and with
// timers a prediction of a one-unit model took 1.4 ms in Chrome and 1.6 in Firefox, 0.23 and 0.39
// without (the inference-speed plan).
// None is made where the device sent work since the last look, which looks at it as well (a
// step's reads waiting while the next step runs).

import { nextTask } from "../../gpu/tasks.js";

// How long a wait looks in every task, in milliseconds, then how often it looks; and the least
// time between two nudges. A nudge in every task slowed Chrome down (0.9 ms for a prediction of
// cifar10 at batch 1, 0.49 with this gap), and one every 0.5 ms or more did too (0.72 to 1.26),
// while Firefox gains nothing from a shorter gap.
const BUSY = 4;
const NUDGE_EVERY_MS = 1;
const GAP = 0.1;

export class Nudges {
    #queue;
    #commands;
    // Submits whose reads are still waiting; the current wait (an object, compared by identity:
    // a wait that stop() ended does nothing more), its timer, and when it started; the device's
    // count of submits when it was last looked at.
    #waiting = 0;
    #wait = null;
    #timer = null;
    #started = 0;
    #nudged = 0;
    #seen = -1;

    constructor(queue, commands) {
        this.#queue = queue;
        this.#commands = commands;
    }

    // Nudges the queue until `values` settle: the reads of a submit, just made.
    during(values) {
        this.#waiting += 1;
        if (this.#wait === null) {
            this.#wait = {};
            this.#started = performance.now();
            this.#nudged = this.#started;
            this.#seen = this.#commands.submits;
            this.#later(this.#wait);
        }
        const settled = () => {
            this.#waiting -= 1;
            if (this.#waiting === 0) {
                this.stop();
            }
        };
        values.then(settled, settled);
    }

    stop() {
        clearTimeout(this.#timer);
        this.#timer = null;
        this.#wait = null;
    }

    #later(wait) {
        if (performance.now() - this.#started < BUSY) {
            nextTask().then(() => this.#nudge(wait));
            return;
        }
        this.#timer = setTimeout(() => this.#nudge(wait), NUDGE_EVERY_MS);
        // In Node, a read that never ends keeps nothing running.
        this.#timer.unref?.();
    }

    #nudge(wait) {
        if (wait !== this.#wait) {
            return;
        }
        const submits = this.#commands.submits;
        const now = performance.now();
        if (now - this.#nudged < GAP) {
            this.#later(wait);
            return;
        }
        this.#nudged = now;
        if (submits === this.#seen) {
            try {
                this.#queue.submit([]);
            } catch {
                // The device is gone: its reads fail, and they end the nudges.
                this.#wait = null;
                return;
            }
        }
        this.#seen = submits;
        this.#later(wait);
    }
}
