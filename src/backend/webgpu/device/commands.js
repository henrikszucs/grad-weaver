// The work a device records until it is sent: one command encoder, and the compute pass that
// dispatches go into. A copy is recorded outside the pass, so it ends the pass first.

export class Commands {
    #gpu;
    #encoder = null;
    #pass = null;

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

    // Sends what was recorded to the device's queue.
    flush() {
        this.endPass();
        if (this.#encoder) {
            this.#gpu.queue.submit([this.#encoder.finish()]);
            this.#encoder = null;
        }
    }

    // Forgets what was recorded, without sending it.
    discard() {
        this.#encoder = null;
        this.#pass = null;
    }
}
