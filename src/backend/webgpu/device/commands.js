// The work a device records until it is sent: one command encoder, and the compute pass that
// dispatches go into. A copy is recorded outside the pass, so it ends the pass first. A buffer
// freed while work is recorded may be one that the work uses: it is destroyed once the work is
// sent (or given up), since WebGPU refuses work that uses a destroyed buffer. Work may be gathered
// (gather()): finished, and sent with the work after it in one submit, which costs a submit's
// time once for all of them; work given up after it (discard()) leaves it as it is. A tool may
// time the dispatches (`timing`): each then has a pass of its own, whose timestamps the tool's
// query set takes, resolved by the tool into the encoder before it is sent.

export class Commands {
    #gpu;
    #encoder = null;
    #pass = null;
    // Command buffers finished and not yet sent (gather()), in their order.
    #gathered = [];
    // Buffers to destroy once what is recorded and gathered is sent, or forgotten.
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

    // The command buffers gathered and not yet sent.
    get gathered() {
        return this.#gathered.length;
    }

    // Destroys a buffer: now if nothing is recorded or gathered, else after that work is sent.
    destroyLater(buffer) {
        if (this.#encoder === null && this.#gathered.length === 0) {
            buffer.destroy();
        } else {
            this.#doomed.push(buffer);
        }
    }

    // Finishes what was recorded, to be sent with the next flush().
    gather() {
        const buffer = this.#finish();
        if (buffer !== null) {
            this.#gathered.push(buffer);
        }
    }

    // Sends what was gathered and recorded to the device's queue, in one submit.
    flush() {
        try {
            const last = this.#finish();
            const buffers = last === null ? this.#gathered : [...this.#gathered, last];
            if (buffers.length > 0) {
                this.#gpu.queue.submit(buffers);
                this.submits += 1;
            }
        } finally {
            this.#gathered = [];
            this.#destroyDoomed();
        }
    }

    // Forgets what was recorded since the last gather(), without sending it. Work gathered before
    // stays to be sent, and so do the buffers it may use.
    discard() {
        this.#encoder = null;
        this.#pass = null;
        if (this.#gathered.length === 0) {
            this.#destroyDoomed();
        }
    }

    // Forgets what was recorded and gathered: the device is gone.
    clear() {
        this.#gathered = [];
        this.discard();
    }

    // The command buffer of what was recorded, or null where nothing was.
    #finish() {
        this.endPass();
        const encoder = this.#encoder;
        if (encoder === null) {
            return null;
        }
        this.#encoder = null;
        this.timing?.resolve(encoder);
        return encoder.finish();
    }

    #destroyDoomed() {
        const doomed = this.#doomed;
        this.#doomed = [];
        doomed.forEach((buffer) => buffer.destroy());
    }
}
