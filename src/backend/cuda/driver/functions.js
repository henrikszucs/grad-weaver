// The functions of NVIDIA's driver API (cuda.h) that the "cuda" backend calls, by their meaning,
// as a profile per major version of the driver maps them to its symbols and C signatures, in the
// form the FFIs take (../../gpu/ffi.js). Only the CUDA 13 profile exists so far: a CUDA 12 driver
// is refused by name until its profile is built and tested (docs/plans/2026-12-15-cuda-backend.md,
// decision 3). Most symbols are the versioned ones of cuda.h (cuMemAlloc_v2, ...), which a driver
// keeps for good, so the profiles share them; one overrides only what changed.
//
// Handles (CUcontext, CUstream, CUevent, CUmodule, CUfunction), device pointers (CUdeviceptr) and
// sizes (size_t) are 64-bit values, bigints; a CUdevice and a CUresult are 32-bit integers; host
// pointers take a typed array, an address (a bigint) or null.

const H = "uint64";        // a handle, a CUdeviceptr or a size_t
const P = "pointer";
const I32 = "int32";
const U32 = "uint32";
const RESULT = "int32";

// [symbol, the CUDA version that brought it (major * 1000 + minor * 10), return, ...arguments].
const fn = (symbol, since, returns, ...parameters) => ({ symbol, since, "arguments": parameters, "return": returns });

/** The CUDA 13 profile: each function, by the name the backend calls it by. */
export const CUDA_13 = {
    // The driver and its devices
    "init": fn("cuInit", 2000, RESULT, U32),
    "driverVersion": fn("cuDriverGetVersion", 2020, RESULT, P),
    "deviceCount": fn("cuDeviceGetCount", 2000, RESULT, P),
    "device": fn("cuDeviceGet", 2000, RESULT, P, I32),
    "deviceName": fn("cuDeviceGetName", 2000, RESULT, P, I32, I32),
    "deviceAttribute": fn("cuDeviceGetAttribute", 2000, RESULT, P, I32, I32),
    "deviceMemory": fn("cuDeviceTotalMem_v2", 3020, RESULT, P, I32),
    "deviceUuid": fn("cuDeviceGetUuid_v2", 11040, RESULT, P, I32),
    "errorName": fn("cuGetErrorName", 6000, RESULT, I32, P),

    // The device's primary context, made current where the device works
    "retainContext": fn("cuDevicePrimaryCtxRetain", 7000, RESULT, P, I32),
    "releaseContext": fn("cuDevicePrimaryCtxRelease_v2", 11000, RESULT, I32),
    "setContext": fn("cuCtxSetCurrent", 4000, RESULT, H),
    "synchronizeContext": fn("cuCtxSynchronize", 2000, RESULT),

    // A stream, and events on it
    "createStream": fn("cuStreamCreate", 2000, RESULT, P, U32),
    "destroyStream": fn("cuStreamDestroy_v2", 4000, RESULT, H),
    "createEvent": fn("cuEventCreate", 2000, RESULT, P, U32),
    "recordEvent": fn("cuEventRecord", 2000, RESULT, H, H),
    "queryEvent": fn("cuEventQuery", 2000, RESULT, H),
    "destroyEvent": fn("cuEventDestroy_v2", 4000, RESULT, H),
    "elapsedTime": fn("cuEventElapsedTime", 2000, RESULT, P, H, H),

    // Memory of the device, and pinned memory of the host
    "allocate": fn("cuMemAlloc_v2", 3020, RESULT, P, H),
    "free": fn("cuMemFree_v2", 3020, RESULT, H),
    "memoryInfo": fn("cuMemGetInfo_v2", 3020, RESULT, P, P),
    "allocateHost": fn("cuMemHostAlloc", 2020, RESULT, P, H, U32),
    "freeHost": fn("cuMemFreeHost", 2000, RESULT, H),
    "copyToDevice": fn("cuMemcpyHtoDAsync_v2", 3020, RESULT, H, H, H, H),
    "copyToHost": fn("cuMemcpyDtoHAsync_v2", 3020, RESULT, H, H, H, H),
    "copyOnDevice": fn("cuMemcpyDtoDAsync_v2", 3020, RESULT, H, H, H, H),

    // Modules of PTX, and launches of their kernels
    "loadModule": fn("cuModuleLoadDataEx", 2010, RESULT, P, P, U32, P, P),
    "unloadModule": fn("cuModuleUnload", 2000, RESULT, H),
    "kernel": fn("cuModuleGetFunction", 2000, RESULT, P, H, P),
    // Its parameters' and extra's addresses as values (bigints), not typed arrays: node:ffi takes a
    // pointer's conversion the slow way, and a launch cost 5.3 µs on the host.
    "launch": fn("cuLaunchKernel", 4000, RESULT, H, U32, U32, U32, U32, U32, U32, U32, H, H, H),

    // Graphs of launches, captured from the stream and launched with one call (device/launches.js)
    "beginCapture": fn("cuStreamBeginCapture_v2", 10010, RESULT, H, U32),
    "endCapture": fn("cuStreamEndCapture", 10000, RESULT, H, P),
    "instantiateGraph": fn("cuGraphInstantiateWithFlags", 11040, RESULT, P, H, H),
    "launchGraph": fn("cuGraphLaunch", 10000, RESULT, H, H),
    "destroyGraph": fn("cuGraphDestroy", 10000, RESULT, H),
    "destroyGraphExec": fn("cuGraphExecDestroy", 10000, RESULT, H)
};

/** A profile's signatures, by symbol, as the FFIs open a library with them. */
export function signaturesOf(profile) {
    return Object.fromEntries(Object.values(profile).map(({ symbol, "arguments": parameters, "return": returns }) => [symbol, { "arguments": parameters, "return": returns }]));
}
