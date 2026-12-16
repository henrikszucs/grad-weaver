// Vulkan's flags that the device's commands, barriers and pipelines pass (VkPipelineStageFlagBits,
// VkAccessFlagBits, VkShaderStageFlagBits, VkPipelineBindPoint, VkCommandPoolCreateFlagBits,
// VkCommandBufferUsageFlagBits, VkSemaphoreType), each by its Vulkan name without the prefix.

// Pipeline stages.
export const ALL_COMMANDS = 0x10000;
export const HOST = 0x4000;
// Memory accesses.
export const MEMORY_READ = 0x8000;
export const MEMORY_WRITE = 0x10000;
export const HOST_READ = 0x2000;
// Shader stages and bind points.
export const STAGE_COMPUTE = 0x20;
export const BIND_POINT_COMPUTE = 1;
// Command pools and buffers, semaphores.
export const RESET_COMMAND_BUFFER = 0x2;
export const ONE_TIME_SUBMIT = 0x1;
export const SEMAPHORE_TIMELINE = 1;
