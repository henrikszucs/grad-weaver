// The work a device records until it is sent: one command encoder, and the compute pass that
// dispatches go into. A copy is recorded outside the pass, so it ends the pass first. A buffer
// freed while work is recorded may be one that the work uses: it is destroyed once the work is
// sent (or given up), since WebGPU refuses work that uses a destroyed buffer.

export class Commands {
    #gpu;
    #encoder = null;
    #pass = null;
    // Buffers to destroy once what is recorded is sent or forgotten.
    #doomed = [];
    // The work sent so far: a count of submits (nudges.js).
    submits = 0;

    constructor(gpu) {
        this.#gpu = gpu;
    }

    // The command encoder, created when the first command is recorded.
    encoder() {
        this.#encoder ??= this.#gpu.createCommandEncoder();
        return this.#encoder;
    }

    // The open compute pass, begun when the first dispatch is recorded.
    pass() {
        if (!this.#pass) {
            this.#pass = this.encoder().beginComputePass();
        }
        return this.#pass;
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
