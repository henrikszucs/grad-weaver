// The queue that a Vulkan device's work goes to (commands.js): the device's queue, a pool of
// command buffers that are reset one at a time, and the timeline semaphore its submits signal;
// and a submit of command buffers to it.

import { RESET_COMMAND_BUFFER, SEMAPHORE_TIMELINE } from "../driver/flags.js";
import { owned } from "../driver/layouts.js";
import { check } from "../driver/results.js";

/** { queue, pool, semaphore } of a device's context ({ driver, device, physical }). */
export function openQueue({ driver: { vk, structure }, device, physical }) {
    const handle = new BigUint64Array(1);
    vk.vkGetDeviceQueue(device, physical.family, 0, handle);
    const [queue] = handle;
    check(vk.vkCreateCommandPool(device, structure("VkCommandPoolCreateInfo", { "flags": RESET_COMMAND_BUFFER, "queueFamilyIndex": physical.family }).bytes, null, handle), "vkCreateCommandPool");
    const [pool] = handle;
    const timeline = structure("VkSemaphoreTypeCreateInfo", { "semaphoreType": SEMAPHORE_TIMELINE, "initialValue": 0 });
    check(vk.vkCreateSemaphore(device, structure("VkSemaphoreCreateInfo", { "pNext": timeline }).bytes, null, handle), "vkCreateSemaphore");
    return { queue, pool, "semaphore": handle[0] };
}

/**
 * Sends ended command buffers (handles) to the queue in one vkQueueSubmit, in their order, which
 * signals the semaphore with `value` once all of them have run. Returns vkQueueSubmit's result.
 */
export function submitTo({ driver: { vk, structure } }, queue, semaphore, commandBuffers, value) {
    const timeline = structure("VkTimelineSemaphoreSubmitInfo", { "signalSemaphoreValueCount": 1, "pSignalSemaphoreValues": owned(BigUint64Array, [value]) });
    const info = structure("VkSubmitInfo", {
        "pNext": timeline,
        "commandBufferCount": commandBuffers.length,
        "pCommandBuffers": owned(BigUint64Array, commandBuffers),
        "signalSemaphoreCount": 1,
        "pSignalSemaphores": owned(BigUint64Array, [semaphore])
    });
    return vk.vkQueueSubmit(queue, 1, info.bytes, 0n);
}
