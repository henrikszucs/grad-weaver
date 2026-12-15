// Memory of a Vulkan device in blocks, as AMD's VMA keeps it: each block one VkDeviceMemory with
// one VkBuffer over all of it, of which the device's buffers are ranges, handed out first-fit and
// given back merged with their free neighbours. Kernels reach a range by its address (the block's
// and its offset: buffers by device address, docs/plans/2026-12-15-vulkan-backend.md), copies by
// its block's VkBuffer and offset; so a buffer costs no Vulkan object, and a device holds many
// more of them than it may allocate memory (maxMemoryAllocationCount). A range larger than half a
// block gets a block of its own. A block of host-visible memory is mapped once, for transfers.

import { OutOfMemoryError } from "../../../errors.js";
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

// Ranges start at multiples of this, for any element type and vector loads.
export const ALIGNMENT = 256;
const aligned = (bytes) => Math.ceil(bytes / ALIGNMENT) * ALIGNMENT;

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
    #blockSize;
    #blocks = [];
    // A dedicated block let go of and kept for the next range it fits (`spare` of the kind).
    #spare = null;

    /**
     * - context:   { driver, device, physical, resource } of the device
     * - kind:      the memory, as memoryTypeFor() takes it ({ required, preferred, avoided }),
     *              `mapped`: true to map each block for the host, and `spare`: true to keep the
     *              last dedicated block let go of for the next large range it fits (staging
     *              memory: a transfer of 823 MB allocated and freed its block in 50 ms more)
     * - blockSize: the bytes of a shared block
     */
    constructor(context, kind, blockSize) {
        this.#context = context;
        this.#kind = kind;
        this.#blockSize = blockSize;
    }

    /**
     * A range of at least `bytes`: { block, offset, size, address, mapped, range } (mapped: an
     * ArrayBuffer over the range, for a mapped kind; range: hazards.js's). Throws OutOfMemoryError
     * where the device has no memory for it.
     */
    allocate(bytes) {
        const size = aligned(Math.max(bytes, 1));
        if (size > this.#blockSize / 2) {
            const spare = this.#spare;
            if (spare !== null && spare.size >= size && spare.size <= 2 * size) {
                this.#spare = null;
                return this.#take(spare, size);
            }
            return this.#take(this.#newBlock(size, true), size);
        }
        for (const block of this.#blocks) {
            const range = !block.dedicated && this.#take(block, size);
            if (range) {
                return range;
            }
        }
        return this.#take(this.#newBlock(this.#blockSize, false), size);
    }

    // Gives a range back; a block left empty is freed, but the last shared one. A range of a
    // block freed already (by destroy()) is left alone.
    release({ block, offset, size }) {
        if (!this.#blocks.includes(block)) {
            return;
        }
        const free = block.free;
        let at = free.findIndex((range) => range.offset > offset);
        at = at === -1 ? free.length : at;
        free.splice(at, 0, { offset, size });
        // Merged with the range after it, then with the one before.
        if (at + 1 < free.length && free[at].offset + free[at].size === free[at + 1].offset) {
            free[at].size += free[at + 1].size;
            free.splice(at + 1, 1);
        }
        if (at > 0 && free[at - 1].offset + free[at - 1].size === free[at].offset) {
            free[at - 1].size += free[at].size;
            free.splice(at, 1);
        }
        const empty = free.length === 1 && free[0].size === block.size;
        if (empty && block.dedicated && this.#kind.spare && (this.#spare === null || this.#spare.size <= block.size)) {
            if (this.#spare !== null) {
                this.#destroyBlock(this.#spare);
            }
            this.#spare = block;
        } else if (empty && (block.dedicated || this.#blocks.filter((each) => !each.dedicated).length > 1)) {
            this.#destroyBlock(block);
        }
    }

    // The bytes of device memory the blocks hold.
    get bytes() {
        return this.#blocks.reduce((sum, block) => sum + block.size, 0);
    }

    destroy() {
        [...this.#blocks].forEach((block) => this.#destroyBlock(block));
        this.#spare = null;
    }

    #take(block, size) {
        const at = block.free.findIndex((range) => range.size >= size);
        if (at === -1) {
            return null;
        }
        const free = block.free[at];
        const offset = free.offset;
        free.offset += size;
        free.size -= size;
        if (free.size === 0) {
            block.free.splice(at, 1);
        }
        const mapped = block.mapped === null ? null : new Uint8Array(block.mapped, offset, size);
        // `range`: the bytes it takes, as the barriers between commands see them (hazards.js).
        const range = { "buffer": block.buffer, "start": offset, "end": offset + size };
        return { block, offset, size, "address": block.address + BigInt(offset), mapped, range };
    }

    #newBlock(size, dedicated) {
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
            const block = { buffer, memory, size, dedicated, "address": 0n, "mapped": null, "free": [{ "offset": 0, size }] };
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
            this.#blocks.push(block);
            return block;
        } catch (error) {
            destroyBuffer();
            throw error;
        }
    }

    #destroyBlock(block) {
        const { driver: { vk }, device } = this.#context;
        this.#blocks.splice(this.#blocks.indexOf(block), 1);
        vk.vkDestroyBuffer(device, block.buffer, null);
        // Freeing the memory unmaps it.
        vk.vkFreeMemory(device, block.memory, null);
        block.mapped = null;
    }
}
