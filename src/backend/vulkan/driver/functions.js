// The Vulkan functions the "vulkan" backend calls, with their C signatures as the FFI takes them:
// each is exported by the Vulkan loader under its name, so none is looked up by
// vkGetInstanceProcAddr. Handles, dispatchable (VkInstance, VkDevice, ...) or not (VkBuffer, ...),
// are 64-bit values, bigints; pointers take a typed array, an address (a bigint) or null;
// VkResult is an int32 (results.js).

const H = "uint64";        // a handle, VkDeviceSize or VkDeviceAddress
const P = "pointer";
const U32 = "uint32";
const RESULT = "int32";
const VOID = "void";

const fn = (returns, ...parameters) => ({ "arguments": parameters, "return": returns });

export const FUNCTIONS = {
    // The instance and the physical devices
    "vkEnumerateInstanceVersion": fn(RESULT, P),
    "vkCreateInstance": fn(RESULT, P, P, P),
    "vkDestroyInstance": fn(VOID, H, P),
    "vkEnumeratePhysicalDevices": fn(RESULT, H, P, P),
    "vkGetPhysicalDeviceProperties2": fn(VOID, H, P),
    "vkGetPhysicalDeviceFeatures2": fn(VOID, H, P),
    "vkGetPhysicalDeviceQueueFamilyProperties": fn(VOID, H, P, P),
    "vkGetPhysicalDeviceMemoryProperties": fn(VOID, H, P),
    "vkEnumerateDeviceExtensionProperties": fn(RESULT, H, P, P, P),

    // The device and its queue
    "vkCreateDevice": fn(RESULT, H, P, P, P),
    "vkDestroyDevice": fn(VOID, H, P),
    "vkDeviceWaitIdle": fn(RESULT, H),
    "vkGetDeviceQueue": fn(VOID, H, U32, U32, P),

    // Memory and buffers
    "vkAllocateMemory": fn(RESULT, H, P, P, P),
    "vkFreeMemory": fn(VOID, H, H, P),
    "vkMapMemory": fn(RESULT, H, H, H, H, U32, P),
    "vkCreateBuffer": fn(RESULT, H, P, P, P),
    "vkDestroyBuffer": fn(VOID, H, H, P),
    "vkGetBufferMemoryRequirements": fn(VOID, H, H, P),
    "vkBindBufferMemory": fn(RESULT, H, H, H, H),
    "vkGetBufferDeviceAddress": fn(H, H, P),

    // Pipelines
    "vkCreateShaderModule": fn(RESULT, H, P, P, P),
    "vkDestroyShaderModule": fn(VOID, H, H, P),
    "vkCreatePipelineLayout": fn(RESULT, H, P, P, P),
    "vkDestroyPipelineLayout": fn(VOID, H, H, P),
    "vkCreateComputePipelines": fn(RESULT, H, H, U32, P, P, P),
    "vkDestroyPipeline": fn(VOID, H, H, P),

    // Command buffers and what they record
    "vkCreateCommandPool": fn(RESULT, H, P, P, P),
    "vkDestroyCommandPool": fn(VOID, H, H, P),
    "vkAllocateCommandBuffers": fn(RESULT, H, P, P),
    "vkBeginCommandBuffer": fn(RESULT, H, P),
    "vkEndCommandBuffer": fn(RESULT, H),
    "vkResetCommandBuffer": fn(RESULT, H, U32),
    "vkFreeCommandBuffers": fn(VOID, H, H, U32, P),
    "vkCmdPipelineBarrier": fn(VOID, H, U32, U32, U32, U32, P, U32, P, U32, P),
    "vkCmdCopyBuffer": fn(VOID, H, H, H, U32, P),
    "vkCmdFillBuffer": fn(VOID, H, H, H, H, U32),
    "vkCmdBindPipeline": fn(VOID, H, U32, H),
    "vkCmdPushConstants": fn(VOID, H, H, U32, U32, U32, P),
    "vkCmdDispatch": fn(VOID, H, U32, U32, U32),
    "vkCmdExecuteCommands": fn(VOID, H, U32, P),
    // Timestamps of a tool's timing of the dispatches (device/timestamps.js)
    "vkCreateQueryPool": fn(RESULT, H, P, P, P),
    "vkDestroyQueryPool": fn(VOID, H, H, P),
    "vkCmdResetQueryPool": fn(VOID, H, H, U32, U32),
    "vkCmdWriteTimestamp": fn(VOID, H, U32, H, U32),
    "vkGetQueryPoolResults": fn(RESULT, H, H, U32, U32, H, P, H, U32),

    // Submits, and the timeline semaphore that tells when they have run
    "vkQueueSubmit": fn(RESULT, H, U32, P, H),
    "vkCreateSemaphore": fn(RESULT, H, P, P, P),
    "vkDestroySemaphore": fn(VOID, H, H, P),
    "vkGetSemaphoreCounterValue": fn(RESULT, H, H, P)
};
