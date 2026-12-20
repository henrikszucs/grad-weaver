// The `errors` namespace: the errors that the library throws or rejects with.

/// <reference lib="es2022.error" />

import { model } from "./model.js";

export namespace errors {
    export class GradWeaverError extends Error {}

    /**
     * `model.create` could not compile the model for a resource. `diagnostics` lists every
     * problem found in every step, not only the first; the message has one line per error.
     */
    export class CompileError extends GradWeaverError {
        constructor(diagnostics: model.Diagnostic[]);
        readonly diagnostics: model.Diagnostic[];
    }

    /** A device allocation failed, or was over the `memory` its resource was added with. */
    export class OutOfMemoryError extends GradWeaverError {
        constructor(resource: string, bytes: number, options?: ErrorOptions);
        readonly resource: string;
        readonly bytes: number;
    }

    /**
     * A GPU device was refused when its resource was added (`backend.addResource`): a probe
     * shader, run on it first, found it calculating below what its backend needs (float32
     * arithmetic to 24 bits, whole numbers up to 2^24, NaN and the infinities where the backend
     * promises them), as WebKit's WebGL 1 does, which reports float32 and calculates at half
     * precision. `shortfalls` says what it got wrong, a line each. The backend "auto" passes
     * over such a device to the next backend.
     */
    export class DeviceRefusedError extends GradWeaverError {
        constructor(resource: string, backend: string, device: string, shortfalls: string[]);
        readonly resource: string;
        readonly backend: string;
        /** The GPU, as the backend names it (its renderer or adapter). */
        readonly device: string;
        readonly shortfalls: string[];
    }

    /**
     * A device or the channel to a remote peer disappeared. A model also rejects with it
     * when its resource was removed with `backend.removeResource`, and until a lost resource
     * is removed. A model on several resources goes on without one that was removed, but the
     * primary: its weights went with it. On "cuda", a kernel that fails on the GPU loses every
     * resource of the backend for the rest of the process, as CUDA has it, and adding one is
     * refused with this error, naming the fault.
     */
    export class ResourceLostError extends GradWeaverError {
        constructor(resource: string, reason?: string);
        readonly resource: string;
    }
}
