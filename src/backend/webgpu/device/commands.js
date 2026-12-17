// The work a device records until it is sent: one command encoder, and the compute pass that
// dispatches go into. A copy is recorded outside the pass, so it ends the pass first. A buffer
// freed while work is recorded may be one that the work uses: it is destroyed once the work is
// sent (or given up), since WebGPU refuses work that uses a destroyed buffer. A tool may time the
// dispatches (`timing`): each then has a pass of its own, whose timestamps the tool's query set
// takes, resolved by the tool into the encoder before it is sent.

export class Commands {
    #gpu;
    #encoder = null;
    #pass = null;
    // Buffers to destroy once what is recorded is sent or forgotten.
    #doomed = [];
    // The work sent so far: a count of submits (nudges.js).
    submits = 0;
    // The device's `timing`: a tool's timing of the dispatches (tests/bench/kernels/webgpu-profile.mjs), or
    // null: { writes(), the timestampWrites of a pass; resolve(encoder), before it is finished }.
    #timing;

    constructor(gpu, timing = () => null) {
        this.#gpu = gpu;
        this.#timing = timing;
    }

    get timing() {
        return this.#timing();
    }

    // The command encoder, created when the first command is recorded.
    encoder() {
        this.#encoder ??= this.#gpu.createCommandEncoder();
        return this.#encoder;
    }

    // The open compute pass, begun when the first dispatch is recorded.
    pass() {
        if (!this.#pass) {
            const timing = this.timing;
            this.#pass = timing === null ? this.encoder().beginComputePass() : this.encoder().beginComputePass({ "timestampWrites": timing.writes() });
        }
        return this.#pass;
    }

    // After a dispatch: while timing, its pass ends, so that each has timestamps of its own.
    dispatched() {
        if (this.timing !== null) {
            this.endPass();
        }
    }

    // Ends the compute pass, if one is open.
    endPass() {
        if (this.#pass) {
            this.#pass.end();
            this.#pass = null;
        }
    }

    // Destroys a buffer: now if nothing is recorded, else after the recorded work is sent.
    destroyLater(buffer) {
        if (this.#encoder === null) {
            buffer.destroy();
        } else {
            this.#doomed.push(buffer);
        }
    }

    // Sends what was recorded to the device's queue.
    flush() {
        this.endPass();
        if (this.#encoder) {
            const encoder = this.#encoder;
            this.#encoder = null;
            try {
                this.timing?.resolve(encoder);
                this.#gpu.queue.submit([encoder.finish()]);
                this.submits += 1;
            } finally {
                this.#destroyDoomed();
            }
        }
    }

    // Forgets what was recorded, without sending it.
    discard() {
        this.#encoder = null;
        this.#pass = null;
        this.#destroyDoomed();
    }

    #destroyDoomed() {
        const doomed = this.#doomed;
        this.#doomed = [];
        doomed.forEach((buffer) => buffer.destroy());
    }
}
