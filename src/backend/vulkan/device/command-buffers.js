// The command buffers of a Vulkan device's work (commands.js), from its pool: begun to be
// recorded, ended after a barrier that makes what their work wrote available to the host, and
// taken back once that work has run or was given up, to be begun again (the pool resets its
// command buffers one at a time, as a begin does).

import { ALL_COMMANDS, HOST, HOST_READ, MEMORY_WRITE, ONE_TIME_SUBMIT } from "../driver/flags.js";
import { check } from "../driver/results.js";

export class CommandBuffers {
    #context;
    #pool;
    // Command buffers taken back, to be begun again.
    #free = [];
    // What every begin and end passes, made once.
    #beginInfo;
    #toHost;

    // `pool`: the device's command pool (queue.js).
    constructor(context, pool) {
        this.#context = context;
        this.#pool = pool;
        const { structure } = context.driver;
        this.#beginInfo = structure("VkCommandBufferBeginInfo", { "flags": ONE_TIME_SUBMIT });
        this.#toHost = structure("VkMemoryBarrier", { "srcAccessMask": MEMORY_WRITE, "dstAccessMask": HOST_READ });
    }

    // A command buffer begun: one taken back, or a new one from the pool.
    begin() {
        const { driver: { vk, structure }, device } = this.#context;
        let commandBuffer = this.#free.pop();
        if (commandBuffer === undefined) {
            const handle = new BigUint64Array(1);
            check(vk.vkAllocateCommandBuffers(device, structure("VkCommandBufferAllocateInfo", { "commandPool": this.#pool, "level": 0, "commandBufferCount": 1 }).bytes, handle), "vkAllocateCommandBuffers");
            [commandBuffer] = handle;
        }
        check(vk.vkBeginCommandBuffer(commandBuffer, this.#beginInfo.bytes), "vkBeginCommandBuffer");
        return commandBuffer;
    }

    // Ends a command buffer, after a barrier that makes what its work wrote available to the host.
    end(commandBuffer) {
        const { vk } = this.#context.driver;
        vk.vkCmdPipelineBarrier(commandBuffer, ALL_COMMANDS, HOST, 0, 1, this.#toHost.bytes, 0, null, 0, null);
        check(vk.vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
    }

    // Takes back a command buffer whose work has run, or was not sent; `reset` for one being
    // recorded, whose commands are dropped.
    takeBack(commandBuffer, reset = false) {
        if (reset) {
            this.#context.driver.vk.vkResetCommandBuffer(commandBuffer, 0);
        }
        this.#free.push(commandBuffer);
    }
}
