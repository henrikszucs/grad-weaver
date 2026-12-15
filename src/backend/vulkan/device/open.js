// Opening a Vulkan device on a physical device (properties.js): one queue of its compute family,
// and the features the backend needs (REQUIRED) with the optional ones that are asked for and
// that it has: float64, float16, and 8- and 16-bit integers in buffers.

import { owned } from "../driver/layouts.js";
import { check, resultName, VK_ERROR_INITIALIZATION_FAILED } from "../driver/results.js";

// The optional features of the backend, by their names in a resource's `options.features`.
export const OPTIONAL_FEATURES = ["float64", "float16", "int16", "int8"];

/**
 * Opens a device of `physical` with those of the `wanted` optional features it has. Resolves to
 * { device, features } (the handle, and the optional features it was opened with); throws where
 * the GPU lacks what the backend needs, or Vulkan refuses it.
 */
export function openDevice(driver, physical, wanted) {
    const { vk, structure } = driver;
    if (physical.family === -1 || physical.features.missing.length > 0) {
        const lacks = physical.family === -1 ? ["a queue that computes"] : physical.features.missing.map((name) => ({ "int64": "64-bit integers in shaders (shaderInt64)", "bufferDeviceAddress": "buffer device addresses", "timelineSemaphore": "timeline semaphores" })[name]);
        throw new Error(`${physical.name} lacks what the "vulkan" backend needs: ${lacks.join(", ")}.`);
    }
    const features = OPTIONAL_FEATURES.filter((name) => wanted.includes(name) && physical.features[name]);
    const has = (name) => (features.includes(name) ? 1 : 0);
    const v12 = structure("VkPhysicalDeviceVulkan12Features", {
        "bufferDeviceAddress": 1,
        "timelineSemaphore": 1,
        "storageBuffer8BitAccess": has("int8"),
        "shaderInt8": has("int8"),
        "shaderFloat16": has("float16")
    });
    const v11 = structure("VkPhysicalDeviceVulkan11Features", { "pNext": v12, "storageBuffer16BitAccess": has("float16") | has("int16") });
    const enabled = structure("VkPhysicalDeviceFeatures2", {
        "pNext": v11,
        "features.shaderInt64": 1,
        "features.shaderFloat64": has("float64"),
        "features.shaderInt16": has("int16")
    });
    const queue = structure("VkDeviceQueueCreateInfo", { "queueFamilyIndex": physical.family, "queueCount": 1, "pQueuePriorities": owned(Float32Array, [1]) });
    const info = structure("VkDeviceCreateInfo", { "pNext": enabled, "queueCreateInfoCount": 1, "pQueueCreateInfos": queue });
    const handle = new BigUint64Array(1);
    const result = vk.vkCreateDevice(physical.handle, info.bytes, null, handle);
    if (result === VK_ERROR_INITIALIZATION_FAILED) {
        throw new Error(`Vulkan could not open ${physical.name} (${resultName(result)}): another program may hold it, or this user may not open the GPU (on Linux, the group "render").`);
    }
    check(result, "vkCreateDevice");
    return { "device": handle[0], features };
}
