// Counts live tensors and the bytes they hold, per resource. "host" is JavaScript memory.
// Backends will report their device allocations here as they are added.

let tensors = 0;
const bytes = new Map([["host", 0]]);

export function trackTensor(resource, byteLength) {
    tensors++;
    bytes.set(resource, (bytes.get(resource) ?? 0) + byteLength);
}

export function untrackTensor(resource, byteLength) {
    tensors--;
    bytes.set(resource, (bytes.get(resource) ?? 0) - byteLength);
}

// Public gw.memory(): a snapshot, so callers cannot change the counters.
export function memory() {
    return { "tensors": tensors, "bytes": Object.fromEntries(bytes) };
}
