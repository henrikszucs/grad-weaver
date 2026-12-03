// The resources added with gw.backend.addResource() (registry.js), by id: { id, backend, device },
// `device` null while it is being made. A module of its own, which imports nothing, so that a
// tensor finds the resource that holds it (core/tensor/) without loading the backends.

export const resources = new Map();

// The resource with this id.
export function getResource(id) {
    const resource = resources.get(id);
    if (!resource?.device) {
        throw new Error(`Unknown resource "${id}". Add it first with gw.backend.addResource().`);
    }
    return resource;
}
