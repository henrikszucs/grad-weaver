// Public gw.backend: the compute resources that models run on.
// So far there is one backend, "js": the CPU reference interpreter. GPU backends and remote
// resources come with later milestones (see docs/plans/).

import { listDTypes } from "../core/dtype.js";

// Backends that exist in this version.
const AVAILABLE = ["js"];

// id -> { id, backend }
const resources = new Map();
let generated = 0;

function notYet(what) {
    return new Error(`${what} is not implemented yet. See docs/plans/ for the milestones.`);
}

// True if this runtime can use the backend.
export async function isAvailable(backend) {
    return AVAILABLE.includes(backend);
}

/**
 * Registers a compute resource and resolves to its id.
 * - id:      generated if not provided
 * - backend: "js", or "auto" for the fastest backend available (which is "js" for now)
 */
export async function addResource(options = {}) {
    const { id, backend } = options;
    if (typeof backend !== "string") {
        throw new TypeError("addResource() needs a \"backend\", e.g. \"js\" or \"auto\".");
    }
    const chosen = backend === "auto" ? AVAILABLE[0] : backend;
    if (!AVAILABLE.includes(chosen)) {
        throw new Error(`Backend "${backend}" is not available. Available backends: ${AVAILABLE.join(", ")}.`);
    }
    if (id !== undefined && (typeof id !== "string" || id === "")) {
        throw new TypeError("A resource id must be a non-empty string.");
    }
    if (id !== undefined && resources.has(id)) {
        throw new Error(`Resource "${id}" already exists.`);
    }
    let resolved = id;
    while (resolved === undefined || resources.has(resolved)) {
        generated++;
        resolved = `${chosen}_${generated}`;
    }
    resources.set(resolved, { "id": resolved, "backend": chosen });
    return resolved;
}

// Frees a resource. Models that use it can no longer run.
export async function removeResource(id) {
    if (!resources.delete(id)) {
        throw new Error(`Unknown resource "${id}".`);
    }
}

export function listResources() {
    return [...resources.values()].map(({ id, backend }) => ({ id, backend, "features": [], "dtypes": listDTypes() }));
}

// For the model: the resource with this id.
export function getResource(id) {
    const resource = resources.get(id);
    if (!resource) {
        throw new Error(`Unknown resource "${id}". Add it first with gw.backend.addResource().`);
    }
    return resource;
}

// For the model: the id of a "js" resource, adding one if there is none.
export async function defaultResource() {
    for (const resource of resources.values()) {
        if (resource.backend === "js") {
            return resource.id;
        }
    }
    return addResource({ "id": resources.has("js") ? undefined : "js", "backend": "js" });
}

// Distributed computing (milestone 8).
export class Channel {
    constructor() {
        throw notYet("gw.backend.Channel");
    }
}

export function createChannel() {
    throw notYet("gw.backend.createChannel()");
}

export function offerResources() {
    throw notYet("gw.backend.offerResources()");
}
