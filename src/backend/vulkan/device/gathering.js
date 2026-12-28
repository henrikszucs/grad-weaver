// The work of submits that do not wait (a device's submit(false): the eager ops' and Computations'
// steps, which read nothing back), gathered and sent in one vkQueueSubmit (commands.js gather()):
// with the next submit that waits, at GATHERED_MOST of them, or in the next task, whichever comes
// first. What a send in the next task fails with is thrown by the next submit that waits (submit()).

import { nextTask } from "../../gpu/tasks.js";

// The most submits whose work is gathered. A vkQueueSubmit cost about 15 µs through node:ffi on the
// RTX 3090, of an eager op's 40 µs a call (docs/plans/done/2026-12-28-eager-ops.md, step 4).
export const GATHERED_MOST = 16;

export class Gathering {
    #commands;
    #alive;
    // What a send failed with, for the next submit that waits; or null.
    #failure = null;

    // `alive()`: whether the device can still send work.
    constructor(commands, alive) {
        this.#commands = commands;
        this.#alive = alive;
    }

    // Gathers the work recorded since the last submit: sent at once if GATHERED_MOST are gathered,
    // else in the next task at the latest.
    add() {
        this.#commands.gather();
        if (this.#commands.gathered >= GATHERED_MOST) {
            this.#send();
        } else if (this.#commands.gathered === 1) {
            nextTask().then(() => this.#send());
        }
    }

    // A submit that waits: throws what a send failed with since, once; else sends what is gathered
    // and recorded (commands.js submit(), `told` passed on), and returns its value.
    submit(told) {
        const failure = this.#failure;
        this.#failure = null;
        if (failure !== null) {
            throw failure;
        }
        return this.#commands.submit(told);
    }

    #send() {
        if (this.#commands.gathered > 0 && this.#alive()) {
            try {
                this.#commands.submit();
            } catch (error) {
                this.#failure ??= error;
            }
        }
    }
}
