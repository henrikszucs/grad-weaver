// A tool's timing of a "cuda" device's dispatches (the device's `timing`, which
// tests/bench/kernels/webgpu-profile.mjs sets): an event that records the time, on the stream before and
// after each dispatch, read once the submit after them has run (the stream's held work) and
// handed to the tool as timing.record(label, ms), with its step's label (`timing.label`, which
// the plan sets). Timed events cost more than the stream's own, so they exist only while a tool
// times.

import { cell } from "../driver/index.js";
import { check } from "../driver/results.js";

export class Timing {
    #cu;
    // Timed events no longer in use.
    #events = [];

    constructor(cu) {
        this.#cu = cu;
    }

    // A timed event recorded on the stream now.
    #record(stream) {
        let event = this.#events.pop();
        if (event === undefined) {
            const handle = cell(BigUint64Array);
            check(this.#cu.createEvent(handle, 0), "cuEventCreate");
            [event] = handle;
        }
        stream.check(this.#cu.recordEvent(event, stream.handle), "cuEventRecord");
        return event;
    }

    /** Runs `dispatch` between two timed events on `stream`, the time between them for `timing`. */
    around(stream, timing, dispatch) {
        const start = this.#record(stream);
        dispatch();
        const end = this.#record(stream);
        const label = timing.label;
        stream.hold(() => {
            const ms = cell(Float32Array);
            if (this.#cu.elapsedTime(ms, start, end) === 0) {
                timing.record(label, ms[0]);
            }
            this.#events.push(start, end);
        });
    }

    destroy() {
        this.#events.splice(0).forEach((event) => this.#cu.destroyEvent(event));
    }
}
