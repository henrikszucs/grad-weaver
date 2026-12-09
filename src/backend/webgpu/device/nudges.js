// Keeps a device's queue moving while its reads wait (index.js submit()). Firefox answers a
// buffer's mapAsync() when its GPU process next looks at the device: at once after a submit, else
// some 100 ms later, so that a read that waits alone (predict(), a callback after every batch)
// took 100 ms where the work took 1. While a read waits, an empty submit every millisecond or so
// (browsers make it 4 after a few) has it answered in about 1 ms. None is made where the device
// sent work since the last look, which looks at it as well (a step's reads waiting while the next
// step runs), nor where reads are answered before the first, as elsewhere they mostly are.

const NUDGE_EVERY_MS = 1;

export class Nudges {
    #queue;
    #commands;
    // Submits whose reads are still waiting; the timer while there are any; the device's count of
    // submits when it was last looked at.
    #waiting = 0;
    #timer = null;
    #seen = -1;

    constructor(queue, commands) {
        this.#queue = queue;
        this.#commands = commands;
    }

    // Nudges the queue until `values` settle: the reads of a submit, just made.
    during(values) {
        this.#waiting += 1;
        if (this.#timer === null) {
            this.#seen = this.#commands.submits;
            this.#later();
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
    }

    #later() {
        this.#timer = setTimeout(() => this.#nudge(), NUDGE_EVERY_MS);
        // In Node, a read that never ends keeps nothing running.
        this.#timer.unref?.();
    }

    #nudge() {
        const submits = this.#commands.submits;
        if (submits === this.#seen) {
            try {
                this.#queue.submit([]);
            } catch {
                // The device is gone: its reads fail, and they end the nudges.
                this.#timer = null;
                return;
            }
        }
        this.#seen = submits;
        this.#later();
    }
}
