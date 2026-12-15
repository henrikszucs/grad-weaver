// What Vulkan's functions return, VkResult: its names (vulkan_core.h), and VulkanError, the
// error of a call that failed, which names the function and the result. The device turns some
// into the library's own errors: VK_ERROR_OUT_OF_DEVICE_MEMORY into OutOfMemoryError, and
// VK_ERROR_DEVICE_LOST into ResourceLostError (device/).

export const VK_SUCCESS = 0;
export const VK_ERROR_OUT_OF_HOST_MEMORY = -1;
export const VK_ERROR_OUT_OF_DEVICE_MEMORY = -2;
export const VK_ERROR_INITIALIZATION_FAILED = -3;
export const VK_ERROR_DEVICE_LOST = -4;
export const VK_ERROR_INCOMPATIBLE_DRIVER = -9;

const NAMES = new Map([
    [0, "VK_SUCCESS"],
    [1, "VK_NOT_READY"],
    [2, "VK_TIMEOUT"],
    [3, "VK_EVENT_SET"],
    [4, "VK_EVENT_RESET"],
    [5, "VK_INCOMPLETE"],
    [-1, "VK_ERROR_OUT_OF_HOST_MEMORY"],
    [-2, "VK_ERROR_OUT_OF_DEVICE_MEMORY"],
    [-3, "VK_ERROR_INITIALIZATION_FAILED"],
    [-4, "VK_ERROR_DEVICE_LOST"],
    [-5, "VK_ERROR_MEMORY_MAP_FAILED"],
    [-6, "VK_ERROR_LAYER_NOT_PRESENT"],
    [-7, "VK_ERROR_EXTENSION_NOT_PRESENT"],
    [-8, "VK_ERROR_FEATURE_NOT_PRESENT"],
    [-9, "VK_ERROR_INCOMPATIBLE_DRIVER"],
    [-10, "VK_ERROR_TOO_MANY_OBJECTS"],
    [-11, "VK_ERROR_FORMAT_NOT_SUPPORTED"],
    [-12, "VK_ERROR_FRAGMENTED_POOL"],
    [-13, "VK_ERROR_UNKNOWN"],
    [-1000012000, "VK_ERROR_INVALID_SHADER_NV"],
    [-1000069000, "VK_ERROR_OUT_OF_POOL_MEMORY"],
    [-1000072003, "VK_ERROR_INVALID_EXTERNAL_HANDLE"],
    [-1000161000, "VK_ERROR_FRAGMENTATION"],
    [-1000257000, "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS"],
    [1000297000, "VK_PIPELINE_COMPILE_REQUIRED"]
]);

/** The name of a VkResult, or its number where it has none here. */
export function resultName(result) {
    return NAMES.get(result) ?? `VkResult ${result}`;
}

// A call of Vulkan that returned an error: `result` (a VkResult) of `call` (the function's name).
export class VulkanError extends Error {
    constructor(call, result) {
        super(`Vulkan: ${call} failed with ${resultName(result)}.`);
        this.name = "VulkanError";
        this.call = call;
        this.result = result;
    }
}

/** Throws a VulkanError where `result`, which `call` returned, is an error (below 0). */
export function check(result, call) {
    if (result < 0) {
        throw new VulkanError(call, result);
    }
    return result;
}
