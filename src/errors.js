// Error classes of the public API (gw.errors).
// Each sets its name explicitly: the build shortens class names, so `new.target.name` or
// `constructor.name` would give a meaningless letter in the bundles.

// The error of everything that is declared in index.d.ts but not implemented yet.
export function notImplemented(what) {
    return new Error(`${what} is not implemented yet. See docs/plans/ for the milestones.`);
}

export class GradWeaverError extends Error {
    constructor(message, options) {
        super(message, options);
        this.name = "GradWeaverError";
    }
}

// A device allocation failed, or would have gone over the limit the resource was added with
// (addResource({ memory }): `limit`, with `used` bytes of it in use), or the device holds no
// value that large (`reason`, which says so).
export class OutOfMemoryError extends GradWeaverError {
    constructor(resource, bytes, { limit, used, reason, ...options } = {}) {
        const why = reason ?? (limit === undefined ? null : `${used} of the ${limit} bytes it may use ("memory") are in use`);
        super(`Resource "${resource}" could not allocate ${bytes} bytes${why === null ? "" : `: ${why}`}.`, options);
        this.name = "OutOfMemoryError";
        this.resource = resource;
        this.bytes = bytes;
    }
}

// A model could not be compiled for a resource. `diagnostics` lists every problem that was found
// (see model.diagnostics()), not only the first; the message is theirs, one per line.
export class CompileError extends GradWeaverError {
    constructor(diagnostics) {
        super(diagnostics.filter((diagnostic) => diagnostic.level === "error").map((diagnostic) => diagnostic.message).join("\n"));
        this.name = "CompileError";
        this.diagnostics = diagnostics;
    }
}

// A device was refused when its resource was added: the probe that a GPU device must pass
// (backend/gpu/probe.js) found it calculating below what its backend needs. `shortfalls` says
// what it got wrong, a line each; "auto" passes over such a device.
export class DeviceRefusedError extends GradWeaverError {
    constructor(resource, backend, device, shortfalls) {
        super(`Resource "${resource}" was refused: ${device} calculates below what the "${backend}" backend needs:\n${shortfalls.map((shortfall) => `- ${shortfall}`).join("\n")}\nThe backend "auto" passes over such a device.`);
        this.name = "DeviceRefusedError";
        this.resource = resource;
        this.backend = backend;
        this.device = device;
        this.shortfalls = shortfalls;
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
