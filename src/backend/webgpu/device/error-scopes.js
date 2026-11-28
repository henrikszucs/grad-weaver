// The error checking of a device: everything it does between two submits runs inside WebGPU
// error scopes, for running out of memory and for invalid work (which would be a bug in a
// kernel). Errors that the device reports outside a scope are kept for the next check.

import { OutOfMemoryError } from "../../../errors.js";

export class ErrorScopes {
    #gpu;
    #resource;
    // True while error scopes are open; close() closes them.
    #scoped = false;
    // Errors the device reported outside an error scope.
    #uncaptured = [];

    constructor(gpu, resource) {
        this.#gpu = gpu;
        this.#resource = resource;
        const record = (event) => this.#uncaptured.push(event.error);
        if (typeof gpu.addEventListener === "function") {
            gpu.addEventListener("uncapturederror", record);
        } else {
            gpu.onuncapturederror = record;
        }
    }

    // Opens the scopes, unless they are open: what the device does from here on until close()
    // is checked for errors.
    open() {
        if (!this.#scoped) {
            this.#gpu.pushErrorScope("out-of-memory");
            this.#gpu.pushErrorScope("validation");
            this.#scoped = true;
        }
    }

    // Closes the scopes. Rejects with what the device reported: running out of memory as an
    // OutOfMemoryError, before invalid work, before an error outside the scopes.
    async close() {
        let found = this.#uncaptured.shift() ?? null;
        if (this.#scoped) {
            this.#scoped = false;
            const validation = this.#gpu.popErrorScope();
            const memory = this.#gpu.popErrorScope();
            const [invalid, exhausted] = await Promise.all([validation, memory]);
            found = exhausted ?? invalid ?? found;
        }
        if (found) {
            if (found.constructor?.name === "GPUOutOfMemoryError") {
                throw new OutOfMemoryError(this.#resource, 0, { "cause": found });
            }
            throw new Error(`WebGPU reported an error on resource "${this.#resource}": ${found.message}`, { "cause": found });
        }
    }
}
