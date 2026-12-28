// When a WebGL device sends its draws to the GPU's process (gl.flush(), at a submit): at once for
// a submit that waits or whose reads wait; for one that waits for nothing (submit(false): the
// eager ops' and Computations' steps, which read nothing back), once FLUSHED_EVERY of them did
// not, or in the next task, as webgpu/device/gathering.js sends a WebGPU device's work. A flush
// sends a round of the context's commands: an add of 1,000 values took 31 µs a call in Edge
// flushed each time, and 10 flushed 16 at a time (docs/plans/done/2026-12-28-eager-ops.md, step 4).

import { nextTask } from "../../gpu/tasks.js";

export const FLUSHED_EVERY = 16;

export class Flushes {
    #gl;
    // Submits since the last flush that did not flush.
    #pending = 0;

    constructor(gl) {
        this.#gl = gl;
    }

    // A submit that waits for nothing: flushes once FLUSHED_EVERY of them did not, else in the
    // next task at the latest.
    later() {
        this.#pending += 1;
        if (this.#pending >= FLUSHED_EVERY) {
            this.now();
        } else if (this.#pending === 1) {
            nextTask().then(() => {
                if (this.#pending > 0) {
                    this.now();
                }
            });
        }
    }

    // Sends the draws made so far.
    now() {
        this.#pending = 0;
        this.#gl.flush();
    }
}
