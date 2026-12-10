// The error checking of a device: its work runs inside WebGPU error scopes, for running out of
// memory and for invalid work (which would be a bug in a kernel), checked at each submit. On a
// GPUDevice of its own, the scopes stay open from the device's first call until the check, and
// errors that the device reports outside a scope are kept for the next check. On the
// application's GPUDevice (the `device` option), whose scopes and errors are the application's
// too, each call that reports errors runs inside scopes pushed and popped in the same synchronous
// code (run()), so that nothing the application does falls into them, and nothing is listened to.

import { OutOfMemoryError } from "../../../errors.js";

export class ErrorScopes {
    #gpu;
    #resource;
    #shared;
    // True while error scopes are open; close() closes them.
    #scoped = false;
    // Errors the device reported outside an error scope.
    #uncaptured = [];
    // The results of scopes already popped since the last check: [validation, memory] Promises.
    #popped = [];

    constructor(gpu, resource, shared = false) {
        this.#gpu = gpu;
        this.#resource = resource;
        this.#shared = shared;
        if (shared) {
            return;
        }
        const record = (event) => this.#uncaptured.push(event.error);
        if (typeof gpu.addEventListener === "function") {
            gpu.addEventListener("uncapturederror", record);
        } else {
            gpu.onuncapturederror = record;
        }
    }

    // Opens the scopes, unless they are open: what the device does from here on until close()
    // is checked for errors. On the application's device, nothing: the errors of work recorded
    // are reported where it is sent, which run() checks.
    open() {
        if (!this.#scoped && !this.#shared) {
            this.#gpu.pushErrorScope("out-of-memory");
            this.#gpu.pushErrorScope("validation");
            this.#scoped = true;
        }
    }

    // Calls `work` (a call on the GPUDevice) inside the scopes, and returns what it returns.
    run(work) {
        if (!this.#shared) {
            this.open();
            return work();
        }
        this.#gpu.pushErrorScope("out-of-memory");
        this.#gpu.pushErrorScope("validation");
        try {
            return work();
        } finally {
            const validation = this.#gpu.popErrorScope();
            this.#popped.push(Promise.all([validation, this.#gpu.popErrorScope()]));
        }
    }

    // Closes the scopes. Rejects with what the device reported: running out of memory as an
    // OutOfMemoryError, before invalid work, before an error outside the scopes (the first of
    // them: every one is taken, so that none is left for the next check, which is of other work).
    async close() {
        const [found = null] = this.#uncaptured.splice(0);
        const popped = this.#popped;
        this.#popped = [];
        if (this.#scoped) {
            this.#scoped = false;
            const validation = this.#gpu.popErrorScope();
            popped.push(Promise.all([validation, this.#gpu.popErrorScope()]));
        }
        const results = await Promise.all(popped);
        const error = results.find(([, exhausted]) => exhausted)?.[1] ?? results.find(([invalid]) => invalid)?.[0] ?? found;
        if (error) {
            if (error.constructor?.name === "GPUOutOfMemoryError") {
                throw new OutOfMemoryError(this.#resource, 0, { "cause": error });
            }
            throw new Error(`WebGPU reported an error on resource "${this.#resource}": ${error.message}`, { "cause": error });
        }
    }
}
