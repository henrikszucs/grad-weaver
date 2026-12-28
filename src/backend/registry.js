// Public gw.backend: the compute resources that models run on.
// Backends so far: "js" and "wasm", the CPU; "webgpu", "webgl2" and "webgl", the GPU; "vulkan", the
// GPU through Vulkan ("auto" takes it on NVIDIA's GPUs: vulkan/index.js); "cuda", an NVIDIA GPU
// through its driver ("auto" takes it first on Windows: cuda/index.js); and "remote", another
// GradWeaver instance's resource (remote/). The two desktop backends come from desktop.js, which
// the browser build replaces with their stand-ins (desktop-stand-ins.js).

import { listDTypes } from "../core/dtype/index.js";
import { limitMemory, limitOf } from "../core/memory-limit.js";
import { requireOptions } from "../core/options.js";
import { setRemoteBytes } from "../core/memory.js";
import { bytesOf } from "../data/memory-size.js";
import { cuda, vulkan } from "./desktop.js";
import { requireInterfaceVersion } from "./interface.js";
import js from "./js/index.js";
import remote from "./remote/index.js";
import wasm from "./wasm/index.js";
import { getResource, resources, tellRemoval } from "./resources.js";
import { webgl, webgl2 } from "./webgl/index.js";
import webgpu from "./webgpu/index.js";

// For the model: the resource with this id (resources.js holds them).
export { getResource };

// The backend modules that exist in this version, by name: the local ones fastest first, then
// "remote", which "auto" never picks. Each implements the backend interface of this version
// (interface.js).
// The backends of the CPU, which "auto" comes to last.
const CPU_BACKENDS = [wasm.name, js.name];
const BACKENDS = new Map([cuda, vulkan, webgpu, webgl2, webgl, wasm, js, remote].map((backend) => [backend.name, backend]));
for (const backend of BACKENDS.values()) {
    requireInterfaceVersion(`Backend "${backend.name}"`, backend.interfaceVersion);
}

/**
 * The backends of this version that run kernels here, for the kernels of plugins: not "remote",
 * whose steps the other instance compiles with its own.
 */
export function kernelBackends() {
    return [...BACKENDS.values()].filter((backend) => backend.runsKernels !== false).map((backend) => backend.name);
}

// The backend of the resource that a model gets when it names none (see defaultResource()).
let defaultBackend = "js";
let generated = 0;
// The pending call of defaultResource(), so that calls made at the same time share it.
let pendingDefault = null;

// True if this runtime can use the backend.
export async function isAvailable(backend) {
    return BACKENDS.has(backend) && BACKENDS.get(backend).isAvailable();
}

// The local backends that this runtime can use and that take "auto" (WebGL passes on a software
// renderer), fastest first, asked one after the other as they are needed: asking a GPU backend
// loads its runtime.
async function* autoBackends() {
    for (const [name, backend] of BACKENDS) {
        if (name !== remote.name && await backend.isAvailable({ "auto": true })) {
            yield name;
        }
    }
}

// Creates the device of a resource of `backend`, under `id` or one made from the backend's name,
// taken before the device exists, so that two calls made at the same time cannot both get it:
// the second of them finds the id taken here.
async function createResource(backend, id, { device, memory, options }) {
    if (id !== undefined && resources.has(id)) {
        throw new Error(`Resource "${id}" already exists.`);
    }
    let resolved = id;
    while (resolved === undefined || resources.has(resolved)) {
        generated++;
        resolved = `${backend}_${generated}`;
    }
    const record = { "id": resolved, backend, "device": null };
    resources.set(resolved, record);
    // Before the device is made, which asks for it.
    limitMemory(resolved, memory);
    try {
        record.device = await BACKENDS.get(backend).createDevice({ "resource": resolved, device, options });
    } catch (error) {
        resources.delete(resolved);
        limitMemory(resolved, undefined);
        throw error;
    }
    return resolved;
}

/**
 * Registers a compute resource and resolves to its id. A GPU device that calculates below what
 * its backend needs is refused (DeviceRefusedError, backend/gpu/probe.js); "auto" then goes on
 * to the next backend, as it does where a device cannot be made.
 * - id:      generated if not provided
 * - backend: "js", "wasm", "webgpu", "webgl2", "webgl", "vulkan", "remote" (another instance's resource,
 *            with options { channel, resource }), or "auto" for the fastest local one available
 * - device:  the GPU (an index or a name, backend/devices.js), or the application's own: a
 *            GPUDevice, a WebGL context or a canvas, which decides the backend
 * - memory:  the most the library allocates on it, in bytes or as "8GB" (core/memory-limit.js).
 *            Default: no limit. Another instance's resource has the limit it was added with there
 * - options: per backend ("js" and "wasm": { threads }; "webgpu": { features, api }; "vulkan":
 *            { features })
 */
export async function addResource(options = {}) {
    const { id, backend, device } = requireOptions(options, ["id", "backend", "device", "memory", "options"], "The options of addResource()");
    if (typeof backend !== "string") {
        throw new TypeError("addResource() needs a \"backend\", e.g. \"js\" or \"auto\".");
    }
    if (backend === "auto" && device !== null && typeof device === "object") {
        throw new TypeError("An application's own device decides the backend: name it rather than \"auto\" (\"webgpu\" for a GPUDevice, \"webgl2\" or \"webgl\" for a WebGL 2 or WebGL 1 context or its canvas).");
    }
    // Only the backend that was asked for is tried: trying a GPU backend loads its runtime.
    if (backend !== "auto" && !(await BACKENDS.get(backend)?.isAvailable({ "options": options.options }))) {
        // Not by asking every backend, which would load the runtime of each. A stand-in (the
        // browser build's desktop backends) says which build has its backend.
        const known = BACKENDS.has(backend) ? (BACKENDS.get(backend).absent ?? "is not available in this runtime") : `is not in this version of GradWeaver, whose backends are ${[...BACKENDS.keys()].join(", ")}`;
        throw new Error(`Backend "${backend}" ${known}. gw.backend.isAvailable() tells which can be used here, and "auto" picks the fastest of them.`);
    }
    if (id !== undefined && (typeof id !== "string" || id === "")) {
        throw new TypeError("A resource id must be a non-empty string.");
    }
    // "host" names JavaScript memory wherever a resource is named (Tensor.resource, to(), gw.memory()).
    if (id === "host") {
        throw new TypeError("A resource cannot have the id \"host\", which names the memory of JavaScript.");
    }
    // Before any backend is asked, which may load a runtime (and again where the id is taken).
    if (id !== undefined && resources.has(id)) {
        throw new Error(`Resource "${id}" already exists.`);
    }
    const memory = options.memory === undefined ? undefined : bytesOf(options.memory, "The \"memory\" of addResource()");
    if (memory !== undefined && backend === remote.name) {
        throw new TypeError("The \"memory\" of another instance's resource is limited there: pass it to addResource() on that instance, where the resource is added.");
    }
    if (backend !== "auto") {
        return createResource(backend, id, { device, memory, "options": options.options });
    }
    // "auto": the fastest whose device is made ("js"'s always is): a device refused by its probe,
    // or one that cannot be made now (a GPU's context the browser no longer gives), is passed
    // over; a TypeError, the call's own mistake, is not.
    let unnamed = null;
    for await (const chosen of autoBackends()) {
        // A GPU that was named and that no GPU backend has: not a CPU in its place.
        if (unnamed !== null && CPU_BACKENDS.includes(chosen)) {
            throw unnamed;
        }
        try {
            return await createResource(chosen, id, { device, memory, "options": options.options });
        } catch (error) {
            unnamed = device !== undefined && error instanceof RangeError ? error : unnamed;
            if (error instanceof TypeError || chosen === "js") {
                throw error;
            }
        }
    }
    throw new Error("No backend is available in this runtime.");
}

// Frees a resource. Models that use it can no longer run.
export async function removeResource(id) {
    const resource = resources.get(id);
    if (!resource?.device) {
        throw new Error(`Unknown resource "${id}".`);
    }
    resources.delete(id);
    tellRemoval(id);
    resource.device.destroy();
    limitMemory(id, undefined);
    setRemoteBytes(id, undefined);
}

/**
 * The GPUs a backend can run on here, which a resource's `device` option chooses by index or name
 * (backend/devices.js): [{ index, name, vendor, powerPreference }]. Empty for a backend without a
 * choice (the CPU backends, "remote"), one that is not available, or an unknown name.
 */
export async function listDevices(backend) {
    const module = BACKENDS.get(backend);
    if (!module?.listDevices || !(await isAvailable(backend))) {
        return [];
    }
    return module.listDevices();
}

/**
 * The bytes the library may allocate on a resource, or undefined without a limit: the `memory` it
 * was added with, here or, for another instance's resource, there.
 */
export function memoryOf(id, device) {
    return limitOf(id)?.bytes ?? device.memoryLimit;
}

// `dtypes` are those the device calculates in itself; a step can use others, which then run
// on the host (see core/compiler/placement.js). `device` is the GPU's name, where it has one;
// `link`, of another instance's resource, the connection to it once measured.
export function listResources() {
    return [...resources.values()].filter((resource) => resource.device).map(({ id, backend, device }) => ({
        id,
        backend,
        ...(typeof device.name === "string" ? { "device": device.name } : {}),
        "features": [...device.features],
        "dtypes": device.dtypes ? [...device.dtypes] : listDTypes(),
        ...(memoryOf(id, device) === undefined ? {} : { "memory": memoryOf(id, device) }),
        ...(device.threads === undefined ? {} : { "threads": device.threads }),
        ...(device.link ? { "link": { ...device.link } } : {})
    }));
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
 * it names none. The tests use it to run every test on "wasm" (tests/helpers/on-wasm.js).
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
