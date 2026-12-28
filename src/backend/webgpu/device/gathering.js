// The work of submits that do not wait (a device's submit(false): the eager ops' and Computations'
// steps, which read nothing back), gathered and sent as one submit (commands.js gather()): by the
// next submit that waits, a write, GATHERED_MOST of them, or in the next task, whichever comes
// first. Its check is left to the next submit that waits (error-scopes.js closeLater()).

import { nextTask } from "../../gpu/tasks.js";

// The most submits whose work is gathered. A submit costs about 30 µs in Node's Dawn and as much
// in Chrome's GPU process: an add of 1,000 values took 70 µs a call in Edge sent alone, and 25
// sent 16 at a time (docs/plans/done/2026-12-28-eager-ops.md, step 4).
export const GATHERED_MOST = 16;

export class Gathering {
    #commands;
    #scopes;
    #alive;

    // `alive()`: whether the device can still send work.
    constructor(commands, scopes, alive) {
        this.#commands = commands;
        this.#scopes = scopes;
        this.#alive = alive;
    }

    // Gathers the work recorded since the last submit: sent at once if GATHERED_MOST are gathered,
    // else in the next task at the latest.
    add() {
        this.#commands.gather();
        if (this.#commands.gathered >= GATHERED_MOST) {
            this.send();
        } else if (this.#commands.gathered === 1) {
            nextTask().then(() => this.send()).catch((error) => this.#scopes.report(error));
        }
    }

    // Sends what was gathered, with what is recorded after it, if anything was gathered.
    send() {
        if (this.#commands.gathered > 0 && this.#alive()) {
            this.#scopes.run(() => this.#commands.flush());
            this.#scopes.closeLater();
        }
    }
}
