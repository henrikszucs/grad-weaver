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

    /** A device allocation failed. */
    export class OutOfMemoryError extends GradWeaverError {
        constructor(resource: string, bytes: number, options?: ErrorOptions);
        readonly resource: string;
        readonly bytes: number;
    }

    /**
     * A device or the channel to a remote peer disappeared. A model also rejects with it
     * when its resource was removed with `backend.removeResource`, and until a lost resource
     * is removed. A model on several resources goes on without one that was removed, but the
     * primary: its weights went with it.
     */
    export class ResourceLostError extends GradWeaverError {
        constructor(resource: string, reason?: string);
        readonly resource: string;
    }
}
