// The resources added with gw.backend.addResource() (registry.js), by id: { id, backend, device },
// `device` null while it is being made; and those told of each resource removed. A module of its
// own, which imports nothing, so that a tensor finds the resource that holds it (core/tensor/), and
// a cache of steps lets go of a removed resource's (ops/eager/cache.js), without loading the
// backends.

export const resources = new Map();

// What is told of each resource removed, with its id, before its device is destroyed.
const removals = new Set();

// The resource with this id.
export function getResource(id) {
    const resource = resources.get(id);
    if (!resource?.device) {
        throw new Error(`Unknown resource "${id}". Add it first with gw.backend.addResource().`);
    }
    return resource;
}

/**
 * Calls `listener(id)` as each resource is removed, before its device is destroyed: for what
 * holds memory of it (kept steps) to free that while the device is there. Returns a function that
 * stops the calls.
 */
export function onRemoval(listener) {
    removals.add(listener);
    return () => removals.delete(listener);
}

// Tells the listeners that the resource `id` is being removed (registry.js removeResource()). A
// listener that throws does not keep the others from being told, nor the resource from going.
export function tellRemoval(id) {
    for (const listener of removals) {
        try {
            listener(id);
        } catch {
            // What it held goes with the device.
        }
    }
}
