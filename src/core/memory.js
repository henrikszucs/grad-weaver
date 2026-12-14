// Counts live tensors and the bytes in use, per resource. "host" is JavaScript memory held by
// tensors; a resource id counts what a backend device has allocated for models, and another
// instance's resource what this instance's models hold there, as its last answer said.

let tensors = 0;
const bytes = new Map([["host", 0]]);
// Remote resource id -> bytes held there.
const elsewhere = new Map();

/** What this instance's models hold on another instance's resource, or undefined when it is gone. */
export function setRemoteBytes(resource, byteLength) {
    if (byteLength === undefined) {
        elsewhere.delete(resource);
    } else {
        elsewhere.set(resource, byteLength);
    }
}

export function trackBytes(resource, byteLength) {
    bytes.set(resource, (bytes.get(resource) ?? 0) + byteLength);
}

/** The bytes counted for a resource now. */
export function bytesIn(resource) {
    return bytes.get(resource) ?? 0;
}

export function untrackBytes(resource, byteLength) {
    const left = (bytes.get(resource) ?? 0) - byteLength;
    // A resource that holds nothing is not listed (except "host").
    if (left === 0 && resource !== "host") {
        bytes.delete(resource);
    } else {
        bytes.set(resource, left);
    }
}

export function trackTensor(resource, byteLength) {
    tensors++;
    trackBytes(resource, byteLength);
}

export function untrackTensor(resource, byteLength) {
    tensors--;
    untrackBytes(resource, byteLength);
}

// Public gw.memory(): a snapshot, so callers cannot change the counters.
export function memory() {
    return { "tensors": tensors, "bytes": { ...Object.fromEntries(bytes), ...Object.fromEntries(elsewhere) } };
}
