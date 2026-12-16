// The GPUs NVIDIA's driver has, each with what the "cuda" backend needs to know of it: its name,
// compute capability, multiprocessors, memory, UUID, and whether Windows' watchdog stops its long
// kernels; and the choice of one by a resource's `device` option (backend/devices.js). Kepler
// (compute capability 3.x), whose last driver is of CUDA 11.4, is refused by name.

import { chooseDevice, noDeviceNamed } from "../../devices.js";
import { cell, openDriver } from "../driver/index.js";
import { check } from "../driver/results.js";

// The oldest compute capability the backend takes: Maxwell's (docs/plans/2026-12-15-cuda-backend.md).
const OLDEST = [5, 0];

// CUdevice_attribute values (cuda.h).
const ATTRIBUTES = {
    "maxThreadsPerBlock": 1, "maxGridX": 5, "sharedPerBlock": 8, "warpSize": 10, "multiprocessors": 16,
    "watchdog": 17, "major": 75, "minor": 76, "sharedPerBlockOptIn": 97
};

let listing = null;

/**
 * Resolves to the GPUs, read once: [{ index, handle, name, uuid, capability: [major, minor], memory
 * (bytes), multiprocessors, watchdog, warpSize, maxThreadsPerBlock, maxGridX, sharedPerBlock,
 * sharedPerBlockOptIn }], or { missing } where the driver cannot be reached.
 */
export function listGpus() {
    listing ??= openDriver().then((driver) => (driver.missing === undefined ? describeGpus(driver) : { "missing": driver.missing }));
    return listing;
}

/** The GPUs of an opened driver (../driver/index.js), as listGpus() gives them. */
export function describeGpus({ cu }) {
    const count = cell(Int32Array);
    check(cu.deviceCount(count), "cuDeviceGetCount");
    return Array.from({ "length": count[0] }, (_, index) => {
        const handle = cell(Int32Array);
        check(cu.device(handle, index), "cuDeviceGet");
        const name = cell(Uint8Array, 256);
        check(cu.deviceName(name, name.length, handle[0]), "cuDeviceGetName");
        const memory = cell(BigUint64Array);
        check(cu.deviceMemory(memory, handle[0]), "cuDeviceTotalMem_v2");
        const uuid = cell(Uint8Array, 16);
        check(cu.deviceUuid(uuid, handle[0]), "cuDeviceGetUuid_v2");
        const attributes = Object.fromEntries(Object.entries(ATTRIBUTES).map(([key, attribute]) => {
            const value = cell(Int32Array);
            check(cu.deviceAttribute(value, attribute, handle[0]), "cuDeviceGetAttribute");
            return [key, value[0]];
        }));
        const { major, minor, watchdog, ...limits } = attributes;
        return {
            index,
            "handle": handle[0],
            "name": new TextDecoder().decode(name.subarray(0, name.indexOf(0))),
            "uuid": uuidText(uuid),
            "capability": [major, minor],
            "memory": Number(memory[0]),
            "watchdog": watchdog === 1,
            ...limits
        };
    });
}

// A UUID as nvidia-smi writes it: GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx.
function uuidText(bytes) {
    const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
    return `GPU-${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

// GPUs as gw.backend.listDevices("cuda") gives them.
const devicesOf = (gpus) => (Array.isArray(gpus) ? gpus.map(({ index, name, uuid }) => ({ index, name, "vendor": "nvidia", uuid, "powerPreference": "high-performance" })) : []);

// The systems on which "auto" takes the backend: those it was measured on (docs/plans/
// 2026-12-15-cuda-backend.md, steps 4 and 7: Linux in WSL, on Windows' driver).
const MEASURED_ON = new Set(["win32", "linux"]);

/**
 * True if "auto" takes the backend where the driver has `gpus` (listGpus()'s) on `platform`
 * (Node's): the first, which it opens, is Maxwell or newer, on a system it was measured on.
 */
export function takenByAuto(gpus, platform) {
    return Array.isArray(gpus) && gpus.length > 0 && MEASURED_ON.has(platform) && !olderThanMaxwell(gpus[0]);
}

// True for a GPU of a compute capability before Maxwell's.
const olderThanMaxwell = ({ capability: [major, minor] }) => major < OLDEST[0] || (major === OLDEST[0] && minor < OLDEST[1]);

/** The GPUs as gw.backend.listDevices("cuda") gives them. */
export async function listCudaDevices() {
    return devicesOf(await listGpus());
}

/**
 * The GPU of a resource, chosen by its `device` option (an index or a name; without one, the
 * first). Rejects where the driver is missing, has no such GPU, or the GPU is older than Maxwell.
 */
export async function gpuFor(device) {
    return chooseGpu(await listGpus(), device);
}

/** The GPU of `device` among `gpus` (listGpus()'s, or its { missing }), as gpuFor() chooses it; throws where there is none. */
export function chooseGpu(gpus, device) {
    if (!Array.isArray(gpus)) {
        throw new Error(`The "cuda" backend cannot run here: ${gpus.missing}.`);
    }
    if (gpus.length === 0) {
        throw new Error("NVIDIA's driver finds no CUDA GPU here.");
    }
    let gpu = gpus[0];
    if (device !== undefined) {
        const listed = devicesOf(gpus);
        const chosen = chooseDevice(listed, device, "cuda");
        if (chosen === null) {
            throw noDeviceNamed(listed, device, "cuda");
        }
        gpu = gpus[chosen.index];
    }
    if (olderThanMaxwell(gpu)) {
        throw new Error(`${gpu.name} is of compute capability ${gpu.capability.join(".")}: the "cuda" backend needs Maxwell (5.0) or newer.`);
    }
    return gpu;
}
