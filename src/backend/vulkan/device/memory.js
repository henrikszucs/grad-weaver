// Memory of a Vulkan device in blocks (../../gpu/blocks.js, as AMD's VMA keeps it): each block one
// VkDeviceMemory with one VkBuffer over all of it, of which the device's buffers are ranges.
// Kernels reach a range by its address (the block's and its offset: buffers by device address,
// docs/plans/2026-12-15-vulkan-backend.md), copies by its block's VkBuffer and offset; so a
// device holds many more buffers than it may allocate memory (maxMemoryAllocationCount). A block
// of host-visible memory is mapped once, for transfers.

import { OutOfMemoryError } from "../../../errors.js";
import { BlockRanges } from "../../gpu/blocks.js";
import { check, VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY } from "../driver/results.js";

// Memory property flags (VkMemoryPropertyFlagBits) and buffer usage flags (VkBufferUsageFlagBits).
export const DEVICE_LOCAL = 0x1;
export const HOST_VISIBLE = 0x2;
export const HOST_COHERENT = 0x4;
export const HOST_CACHED = 0x8;
// Memory a block never takes: lazily allocated, protected, and AMD's device-coherent and uncached.
const NEVER = 0x10 | 0x20 | 0x40 | 0x80;
const USAGE = 0x1 | 0x2 | 0x20 | 0x20000;   // transfer source and target, storage, device address
const MEMORY_ALLOCATE_DEVICE_ADDRESS = 0x2;
const WHOLE_SIZE = 0xffffffffffffffffn;

/**
 * The index of the memory type of a device (physical: properties.js) for a block: one that has
 * the `required` flags, then most of the `preferred`, then fewest of the `avoided`; -1 if none.
 * `allowed`: the types a buffer can use (VkMemoryRequirements' memoryTypeBits).
 */
export function memoryTypeFor(memoryTypes, allowed, { required, preferred = 0, avoided = 0 }) {
    const bits = (value) => value.toString(2).replace(/0/g, "").length;
    let best = -1;
    let bestScore = -Infinity;
    memoryTypes.forEach(({ flags }, index) => {
        if ((allowed & (1 << index)) === 0 || (flags & required) !== required || (flags & NEVER) !== 0) {
            return;
        }
        const score = bits(flags & preferred) * 8 - bits(flags & avoided);
        if (score > bestScore) {
            [best, bestScore] = [index, score];
        }
    });
    return best;
}

export class Blocks {
    #context;
    #kind;
    #ranges;
    // Calls a function once the work that may use a block has run, or null (commands.js).
    #later;
    // Blocks left empty, taken out of use, and destroyed once that work has run.
    #retiring = new Set();

    /**
     * - context:   { driver, device, physical, resource } of the device
     * - kind:      the memory, as memoryTypeFor() takes it ({ required, preferred, avoided }),
     *              `mapped`: true to map each block for the host, and `spare`: true to keep the
     *              largest dedicated block let go of for the next large range it fits
     * - blockSize: the bytes of a shared block
     * - later:     a function that calls its argument once the work recorded and sent so far has
     *              run (Commands' afterWork()): a block left empty is destroyed then, since work
     *              that still uses its memory would lose the device; or null, for memory whose
     *              ranges are given back only once Vulkan says their work has run (the staging
     *              of writes; that of reads is given back once the GPU's word says so, waits.js)
     */
    constructor(context, kind, blockSize, later = null) {
        this.#context = context;
        this.#kind = kind;
        this.#later = later;
        this.#ranges = new BlockRanges({ blockSize, "spare": Boolean(kind.spare), "make": (size) => this.#newBlock(size), "unmake": (block) => this.#retire(block) });
    }

    /**
     * A range of at least `bytes`: { block, offset, size, address, mapped, range } (mapped: a
     * Uint8Array over the range, for a mapped kind; range: hazards.js's). Throws OutOfMemoryError
     * where the device has no memory for it.
     */
    allocate(bytes) {
        const taken = this.#ranges.allocate(bytes);
        // `range`: the bytes it takes, as the barriers between commands see them (hazards.js).
        taken.range = { "buffer": taken.block.buffer, "start": taken.offset, "end": taken.offset + taken.size };
        return taken;
    }

    // Gives a range back (../../gpu/blocks.js).
    release(range) {
        this.#ranges.release(range);
    }

    // The bytes of device memory the blocks hold, those still to be destroyed too.
    get bytes() {
        return [...this.#retiring].reduce((sum, block) => sum + block.size, this.#ranges.bytes);
    }

    // After the device has stopped, and its commands are gone: every block at once.
    destroy() {
        this.#later = null;
        this.#ranges.destroy();
        this.#retiring.forEach((block) => this.#destroyBlock(block));
        this.#retiring.clear();
    }

    // A block that no range uses any more: destroyed once the work that may use it has run.
    #retire(block) {
        if (this.#later === null) {
            this.#destroyBlock(block);
            return;
        }
        this.#retiring.add(block);
        this.#later(() => {
            if (this.#retiring.delete(block)) {
                this.#destroyBlock(block);
            }
        });
    }

    #newBlock(size) {
        const { driver: { vk, structure }, device, physical, resource } = this.#context;
        const handle = new BigUint64Array(1);
        check(vk.vkCreateBuffer(device, structure("VkBufferCreateInfo", { size, "usage": USAGE }).bytes, null, handle), "vkCreateBuffer");
        const [buffer] = handle;
        const destroyBuffer = () => vk.vkDestroyBuffer(device, buffer, null);
        try {
            const requirements = structure("VkMemoryRequirements");
            vk.vkGetBufferMemoryRequirements(device, buffer, requirements.bytes);
            const type = memoryTypeFor(physical.memoryTypes, requirements.get("memoryTypeBits"), this.#kind);
            if (type === -1) {
                throw new Error(`Vulkan: ${physical.name} has no memory of the kind the "vulkan" backend needs.`);
            }
            const flags = structure("VkMemoryAllocateFlagsInfo", { "flags": MEMORY_ALLOCATE_DEVICE_ADDRESS });
            const info = structure("VkMemoryAllocateInfo", { "pNext": flags, "allocationSize": requirements.get("size"), "memoryTypeIndex": type });
            const result = vk.vkAllocateMemory(device, info.bytes, null, handle);
            if (result === VK_ERROR_OUT_OF_DEVICE_MEMORY || result === VK_ERROR_OUT_OF_HOST_MEMORY) {
                throw new OutOfMemoryError(resource, size, { "reason": `${physical.name} has no free block of ${size} bytes` });
            }
            check(result, "vkAllocateMemory");
            const [memory] = handle;
            const block = { buffer, memory, size, "address": 0n, "mapped": null };
            try {
                check(vk.vkBindBufferMemory(device, buffer, memory, 0n), "vkBindBufferMemory");
                block.address = vk.vkGetBufferDeviceAddress(device, structure("VkBufferDeviceAddressInfo", { buffer }).bytes);
                if (this.#kind.mapped) {
                    check(vk.vkMapMemory(device, memory, 0n, WHOLE_SIZE, 0, handle), "vkMapMemory");
                    block.mapped = this.#context.driver.memoryAt(handle[0], size);
                }
            } catch (error) {
                vk.vkFreeMemory(device, memory, null);
                throw error;
            }
            return block;
        } catch (error) {
            destroyBuffer();
            throw error;
        }
    }

    #destroyBlock(block) {
        const { driver: { vk }, device } = this.#context;
        vk.vkDestroyBuffer(device, block.buffer, null);
        // Freeing the memory unmaps it.
        vk.vkFreeMemory(device, block.memory, null);
    }
}
