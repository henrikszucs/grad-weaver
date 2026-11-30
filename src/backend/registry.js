// Public gw.backend: the compute resources that models run on.
// Backends so far: "js" and "wasm", the CPU, and "webgpu". The others and remote resources come
// with later milestones (see docs/plans/).

import { listDTypes } from "../core/dtype/index.js";
import { notImplemented as notYet } from "../errors.js";
import js from "./js/index.js";
import wasm from "./wasm/index.js";
import webgpu from "./webgpu/index.js";

// The version of the backend interface this library speaks (see "Backend interface" in
// docs/plans/core-architecture.md).
const INTERFACE_VERSION = 1;

// The backend modules that exist in this version, by name, fastest first. "auto" passes over a
// backend that says `auto: false` (one that is not faster yet than one after it).
const BACKENDS = new Map([[webgpu.name, webgpu], [wasm.name, wasm], [js.name, js]]);
for (const backend of BACKENDS.values()) {
    if (backend.interfaceVersion !== INTERFACE_VERSION) {
        throw new Error(`Backend "${backend.name}" implements backend interface ${backend.interfaceVersion}, but this version of GradWeaver needs ${INTERFACE_VERSION}.`);
    }
}

// id -> { id, backend, device }. `device` is null while the device is being created.
const resources = new Map();
// The backend of the resource that a model gets when it names none (see defaultResource()).
let defaultBackend = "js";
let generated = 0;
// The pending call of defaultResource(), so that calls made at the same time share it.
let pendingDefault = null;

// True if this runtime can use the backend.
export async function isAvailable(backend) {
    return BACKENDS.has(backend) && BACKENDS.get(backend).isAvailable();
}

// The backends this runtime can use, fastest first.
async function availableBackends() {
    const available = [];
    for (const name of BACKENDS.keys()) {
        if (await isAvailable(name)) {
            available.push(name);
        }
    }
    return available;
}

/**
 * Registers a compute resource and resolves to its id.
 * - id:      generated if not provided
 * - backend: "js", "wasm", "webgpu", or "auto" for the fastest backend available
 */
export async function addResource(options = {}) {
    const { id, backend } = options;
    if (typeof backend !== "string") {
        throw new TypeError("addResource() needs a \"backend\", e.g. \"js\" or \"auto\".");
    }
    // Only the backend that was asked for is tried: trying a GPU backend loads its runtime.
    let chosen = backend;
    if (backend === "auto") {
        chosen = (await availableBackends()).find((name) => BACKENDS.get(name).auto !== false);
    } else if (!(await isAvailable(backend))) {
        chosen = undefined;
    }
    if (chosen === undefined) {
        throw new Error(`Backend "${backend}" is not available. Available backends: ${(await availableBackends()).join(", ")}.`);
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
    // The id is taken before the device exists, so that two calls made at the same time
    // cannot both get it.
    const record = { "id": resolved, "backend": chosen, "device": null };
    resources.set(resolved, record);
    try {
        record.device = await BACKENDS.get(chosen).createDevice({ "resource": resolved, "device": options.device, "options": options.options });
    } catch (error) {
        resources.delete(resolved);
        throw error;
    }
    return resolved;
}

// Frees a resource. Models that use it can no longer run.
export async function removeResource(id) {
    const resource = resources.get(id);
    if (!resource?.device) {
        throw new Error(`Unknown resource "${id}".`);
    }
    resources.delete(id);
    resource.device.destroy();
}

// `dtypes` are those the device calculates in itself; a step can use others, which then run
// on the host (see core/compiler/placement.js).
export function listResources() {
    return [...resources.values()].filter((resource) => resource.device).map(({ id, backend, device }) => ({
        id,
        backend,
        "features": [...device.features],
        "dtypes": device.dtypes ? [...device.dtypes] : listDTypes(),
        ...(device.threads === undefined ? {} : { "threads": device.threads })
    }));
}

// For the model: the resource with this id.
export function getResource(id) {
    const resource = resources.get(id);
    if (!resource?.device) {
        throw new Error(`Unknown resource "${id}". Add it first with gw.backend.addResource().`);
    }
    return resource;
}

// For the model: the id of a resource of the default backend ("js"), adding one if there is none.
export async function defaultResource() {
    for (const resource of resources.values()) {
        if (resource.backend === defaultBackend && resource.device) {
            return resource.id;
        }
    }
    pendingDefault ??= addResource({ "id": resources.has(defaultBackend) ? undefined : defaultBackend, "backend": defaultBackend }).finally(() => {
        pendingDefault = null;
    });
    return pendingDefault;
}

/**
 * Not public: makes another CPU backend the default one, that of the resource a model gets when
 * it names none. The tests use it to run every test on "wasm" (tests/on-wasm.js).
 */
export function setDefaultBackend(name) {
    if (!BACKENDS.has(name)) {
        throw new Error(`Unknown backend "${name}".`);
    }
    defaultBackend = name;
}

/** Not public: the default backend (see setDefaultBackend()), and its module. */
export function getDefaultBackend() {
    return { "name": defaultBackend, "module": BACKENDS.get(defaultBackend) };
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
