// What the driver's functions return, CUresult: the names of those the backend meets (cuda.h),
// and CudaError, the error of a call that failed, which names the function and the result. The
// device turns some into the library's own errors: CUDA_ERROR_OUT_OF_MEMORY into
// OutOfMemoryError, and those that leave the context unusable (LOST) into ResourceLostError.

export const CUDA_SUCCESS = 0;
export const CUDA_ERROR_OUT_OF_MEMORY = 2;
export const CUDA_ERROR_NO_DEVICE = 100;
export const CUDA_ERROR_NOT_READY = 600;

const NAMES = new Map([
    [0, "CUDA_SUCCESS"], [1, "CUDA_ERROR_INVALID_VALUE"], [2, "CUDA_ERROR_OUT_OF_MEMORY"],
    [3, "CUDA_ERROR_NOT_INITIALIZED"], [4, "CUDA_ERROR_DEINITIALIZED"], [35, "CUDA_ERROR_INSUFFICIENT_DRIVER"],
    [46, "CUDA_ERROR_DEVICE_UNAVAILABLE"], [100, "CUDA_ERROR_NO_DEVICE"], [101, "CUDA_ERROR_INVALID_DEVICE"],
    [200, "CUDA_ERROR_INVALID_IMAGE"], [201, "CUDA_ERROR_INVALID_CONTEXT"], [209, "CUDA_ERROR_NO_BINARY_FOR_GPU"],
    [218, "CUDA_ERROR_INVALID_PTX"], [221, "CUDA_ERROR_JIT_COMPILATION_DISABLED"], [222, "CUDA_ERROR_UNSUPPORTED_PTX_VERSION"],
    [300, "CUDA_ERROR_INVALID_SOURCE"], [400, "CUDA_ERROR_INVALID_HANDLE"], [500, "CUDA_ERROR_NOT_FOUND"],
    [600, "CUDA_ERROR_NOT_READY"], [700, "CUDA_ERROR_ILLEGAL_ADDRESS"], [701, "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"],
    [702, "CUDA_ERROR_LAUNCH_TIMEOUT"], [714, "CUDA_ERROR_HARDWARE_STACK_ERROR"], [715, "CUDA_ERROR_ILLEGAL_INSTRUCTION"],
    [716, "CUDA_ERROR_MISALIGNED_ADDRESS"], [717, "CUDA_ERROR_INVALID_ADDRESS_SPACE"], [718, "CUDA_ERROR_INVALID_PC"],
    [719, "CUDA_ERROR_LAUNCH_FAILED"], [999, "CUDA_ERROR_UNKNOWN"]
]);

// Results after which the context cannot be used again: a kernel stopped by Windows' watchdog,
// or one that failed on the GPU. The device is lost (device/index.js).
export const LOST = new Set([700, 702, 714, 715, 716, 717, 718, 719]);

/** The name of a CUresult. */
export function resultName(result) {
    return NAMES.get(result) ?? `CUresult ${result}`;
}

export class CudaError extends Error {
    constructor(call, result, detail = "") {
        super(`CUDA: ${call} failed with ${resultName(result)}${detail ? `: ${detail}` : ""}.`);
        this.name = "CudaError";
        this.call = call;
        this.result = result;
    }
}

/** Throws a CudaError where `result` is not CUDA_SUCCESS. */
export function check(result, call) {
    if (result !== CUDA_SUCCESS) {
        throw new CudaError(call, result);
    }
}
