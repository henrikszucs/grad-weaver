// Error classes of the public API (gw.errors).

export class GradWeaverError extends Error {
    constructor(message, options) {
        super(message, options);
        this.name = new.target.name;
    }
}

// A device allocation failed.
export class OutOfMemoryError extends GradWeaverError {
    constructor(resource, bytes) {
        super(`Resource "${resource}" could not allocate ${bytes} bytes.`);
        this.resource = resource;
        this.bytes = bytes;
    }
}

// A device, or the channel to a remote peer, disappeared.
export class ResourceLostError extends GradWeaverError {
    constructor(resource, reason) {
        super(`Resource "${resource}" was lost${reason ? `: ${reason}` : "."}`);
        this.resource = resource;
    }
}
