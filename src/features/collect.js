// What each backend does with each dtype and each op, read from the registries as a compiled step
// reads them (core/runtime/executable/sides.js): the kernels a backend registered and the dtypes
// each takes, its kernel generator, and what its device stores. Importing the backends registers
// their kernels; no device is opened: a GPU backend's device is stood in for by its class's own
// canStore() and storageDType() on the `target` such a device has, so a change there shows here
// (and one that makes them need more than `target` fails loudly). What this cannot see is in
// docs/architecture/backend-features.md ("How this document is kept").

import { getGenerator, hostDType, kernelUsable, listKernels } from "../backend/kernels.js";
import { kernelBackends } from "../backend/registry.js";
import { VulkanDevice } from "../backend/vulkan/device/index.js";
import { OPS as WASM_OPS } from "../backend/wasm/elementwise-text.js";
import { WebGlDevice } from "../backend/webgl/device/index.js";
import { WebGpuDevice } from "../backend/webgpu/device/index.js";
import { getDType, listDTypes } from "../core/dtype/index.js";
import { hasReferenceKernel } from "../ops/reference/index.js";
import { listOps } from "../ops/registry.js";

// Dtypes made by name besides the built-in ones, at the limits of what the GPU backends hold:
// packed integers of 24, 30 and 31 bits, and a packed float wider than float32 holds.
const LIMITS = ["int24", "int30", "int31", "float24_e8m15"];

const CPU = Object.freeze({ "hostMemory": true, "features": new Set() });
const gpu = (Device, target) => Object.freeze({ "hostMemory": false, "features": new Set(), target, "canStore": Device.prototype.canStore, "storageDType": Device.prototype.storageDType });

// A device of each backend that runs kernels, as kernel selection sees it. "webgpu" is without
// "shader-f16", which changes only what a buffer holds narrow floats in (F16 below); "vulkan" has
// every optional feature, as a GPU of today opens it (without one, what needs it stays on the host).
const DEVICES = {
    "js": CPU,
    "wasm": CPU,
    "vulkan": gpu(VulkanDevice, { "float64": true, "float16": true, "int16": true, "int8": true }),
    "webgpu": gpu(WebGpuDevice, { "f16": false }),
    "webgl2": gpu(WebGlDevice, { "version": 2, "texels": "words" }),
    "webgl": gpu(WebGlDevice, { "version": 1, "texels": "floats" })
};
const F16 = gpu(WebGpuDevice, { "f16": true });

// Backends being built, left out of the tables until they are offered to users: "cuda", whose
// rows come with step 6 of docs/plans/2026-12-15-cuda-backend.md.
const BEING_BUILT = new Set(["cuda"]);

/** The backends that run kernels, slowest first, as the README lists them. */
export function backends() {
    const names = kernelBackends().reverse().filter((name) => !BEING_BUILT.has(name));
    const unknown = names.filter((name) => !Object.hasOwn(DEVICES, name));
    if (unknown.length > 0) {
        throw new Error(`src/features/collect.js has no device for backend ${unknown.join(", ")}: add it to DEVICES.`);
    }
    return names;
}

/** The dtypes the tables are about: the built-in ones, then LIMITS. */
export function dtypes() {
    return [...new Set([...listDTypes(), ...LIMITS.map((name) => getDType(name).name)])];
}

const isGraph = (op) => !hasReferenceKernel(op.name) && !op.decompose && !op.passthrough;
const general = (backend, op) => listKernels(backend, op).filter((kernel) => kernel.supports === null);
const takes = (backend, op, dtype) => general(backend, op).some((kernel) => kernelUsable(kernel, dtype, DEVICES[backend]));
const stores = (backend, dtype) => DEVICES[backend].hostMemory || DEVICES[backend].canStore(dtype);

// True if the backend's generator has code for the op alone, on values of one dtype.
function emits(backend, op, dtype) {
    const instruction = { "op": op.name, "attrs": {}, "inputs": op.inputs.map((_, index) => index), "output": op.inputs.length };
    const values = [...op.inputs, null].map(() => ({ dtype, "shape": [1] }));
    try {
        return getGenerator(backend).canEmit(instruction, { values }) === true;
    } catch {
        return false;
    }
}

/**
 * What each backend holds a dtype in: { dtype, held: { backend: dtype name or null } }, null where
 * only the host holds it; with "webgpu+f16", a "webgpu" device that has "shader-f16". `given`
 * lists, per backend, the ops whose kernels give a dtype that the device does not store.
 */
export function dtypeRows() {
    const names = backends();
    const ops = listOps();
    return dtypes().map((dtype) => {
        const held = {};
        const given = {};
        for (const backend of names) {
            const device = DEVICES[backend];
            held[backend] = device.hostMemory ? hostDType(dtype) : (device.canStore(dtype) ? device.storageDType(dtype) : null);
            given[backend] = held[backend] === null ? ops.filter((op) => takes(backend, op.name, dtype)).map((op) => op.name) : [];
        }
        held["webgpu+f16"] = F16.canStore(dtype) ? F16.storageDType(dtype) : null;
        return { dtype, held, given };
    });
}

/**
 * How a backend runs an op:
 * - kind:   "graph" (a value of the graph, no work), "memory" (its result shares its input's
 *           memory), "shapes" (`dim` on a device with memory of its own: known from shapes),
 *           "fused" (element-wise: generated code, alone or in a group), "kernel", "parts"
 *           (a composite op, lowered to its decomposition), "host" (no kernel takes it on the
 *           device: placement leaves it to the host) or "inherited" (the "js" kernels', on "wasm")
 * - names:  the backend's own kernels of it, by the last part of their names; one that has
 *           limits (`supports`) ends in "*"
 * - kept:   of the dtypes the device stores, those a kernel without limits takes (or generated
 *           code); `left`: the others, which run as `rest`: "parts" or "host"
 * - generated: for a fused op on "wasm", "wasm" or "js": what its code is generated as
 */
export function statusOf(op, backend) {
    const device = DEVICES[backend];
    if (isGraph(op)) {
        return { "kind": "graph", "names": [], "kept": [], "left": [] };
    }
    if (op.passthrough) {
        return { "kind": "memory", "names": [], "kept": [], "left": [] };
    }
    const own = listKernels(backend, op.name).filter((kernel) => kernel.backend === backend);
    const names = own.map((kernel) => kernel.name.split(".").slice(2).join(".") + (kernel.supports === null ? "" : "*"));
    const stored = dtypes().filter((dtype) => stores(backend, dtype));
    const fused = op.elementwise && stored.some((dtype) => emits(backend, op, dtype));
    const kept = stored.filter((dtype) => takes(backend, op.name, dtype) || (fused && emits(backend, op, dtype)));
    const left = stored.filter((dtype) => !kept.includes(dtype));
    const rest = op.decompose ? "parts" : "host";
    let kind = kept.length === 0 ? rest : (fused ? "fused" : "kernel");
    if (op.name === "dim" && !device.hostMemory) {
        kind = "shapes";
    } else if (kind === "kernel" && own.length === 0) {
        kind = "inherited";
    }
    return { kind, names, kept, left, rest, ...(fused && backend === "wasm" ? { "generated": Object.hasOwn(WASM_OPS, op.name) ? "wasm" : "js" } : {}) };
}

/** Every op of the registry, in its order, with its status on each backend: { op, composite, on }. */
export function opRows() {
    const names = backends();
    return listOps().map((op) => ({ "op": op.name, "composite": op.decompose !== null, "on": Object.fromEntries(names.map((backend) => [backend, statusOf(op, backend)])) }));
}

/**
 * What a backend runs another way than the others, the labels of the website's Ops pages
 * (docs/website/pages/docs/ops/): [{ op, backend, kind }], kind "parts" for a composite op that
 * another backend has a kernel for and this one lowers, "host" for an op no kernel of it takes.
 */
export function gaps() {
    const rows = opRows();
    const found = [];
    for (const { op, on } of rows) {
        const somewhere = Object.values(on).some((status) => status.kind === "kernel" || status.kind === "inherited");
        for (const [backend, status] of Object.entries(on)) {
            if (status.kind === "host" || (status.kind === "parts" && somewhere)) {
                found.push({ op, backend, "kind": status.kind });
            }
        }
    }
    return found;
}

/** The ops that "js" has a kernel for beyond the reference one, and "wasm" none of its own. */
export function withoutWebAssembly() {
    return opRows().filter(({ on }) => on.js.names.some((name) => name !== "reference") && on.wasm.names.length === 0).map(({ op }) => op);
}
