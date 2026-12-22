// Vulkan's flags that the device's commands, barriers and pipelines pass (VkPipelineStageFlagBits,
// VkAccessFlagBits, VkShaderStageFlagBits, VkPipelineBindPoint, VkCommandPoolCreateFlagBits,
// VkCommandBufferUsageFlagBits, VkCommandBufferLevel, VkSemaphoreType), each by its Vulkan name
// without the prefix.

// Pipeline stages.
export const COMPUTE_SHADER = 0x800;
export const TRANSFER = 0x1000;
export const ALL_COMMANDS = 0x10000;
export const HOST = 0x4000;
// Memory accesses.
export const SHADER_READ = 0x20;
export const SHADER_WRITE = 0x40;
export const TRANSFER_READ = 0x800;
export const TRANSFER_WRITE = 0x1000;
export const MEMORY_READ = 0x8000;
export const MEMORY_WRITE = 0x10000;
export const HOST_READ = 0x2000;
// Shader stages and bind points.
export const STAGE_COMPUTE = 0x20;
export const BIND_POINT_COMPUTE = 1;
// Command pools and buffers, semaphores.
export const RESET_COMMAND_BUFFER = 0x2;
export const ONE_TIME_SUBMIT = 0x1;
export const SIMULTANEOUS_USE = 0x4;
export const SECONDARY = 1;
export const SEMAPHORE_TIMELINE = 1;
