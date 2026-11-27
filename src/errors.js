// Error classes of the public API (gw.errors).
// Each sets its name explicitly: the build shortens class names, so `new.target.name` or
// `constructor.name` would give a meaningless letter in the bundles.

export class GradWeaverError extends Error {
    constructor(message, options) {
        super(message, options);
        this.name = "GradWeaverError";
    }
}

// A device allocation failed.
export class OutOfMemoryError extends GradWeaverError {
    constructor(resource, bytes) {
        super(`Resource "${resource}" could not allocate ${bytes} bytes.`);
        this.name = "OutOfMemoryError";
        this.resource = resource;
        this.bytes = bytes;
    }
}

// A device, or the channel to a remote peer, disappeared.
export class ResourceLostError extends GradWeaverError {
    constructor(resource, reason) {
        super(`Resource "${resource}" was lost${reason ? `: ${reason}` : "."}`);
        this.name = "ResourceLostError";
        this.resource = resource;
    }
}
