// Memory in blocks, of which buffers are ranges, as AMD's VMA keeps Vulkan's: ranges are handed
// out first-fit at multiples of ALIGNMENT and given back merged with their free neighbours, so a
// buffer costs no object of the GPU's API, and a device holds many more of them than it may
// allocate memory. A range larger than half a block gets a block of its own (dedicated); with
// `spare`, the largest dedicated block let go of is kept for the next range it fits (staging
// memory: a transfer of 823 MB allocated and freed its block in 50 ms more). The native GPU
// backends make and free the blocks ("vulkan": vulkan/device/memory.js; "cuda":
// cuda/device/memory.js).

// Ranges start at multiples of this, for any element type and vector loads.
export const ALIGNMENT = 256;
const aligned = (bytes) => Math.ceil(bytes / ALIGNMENT) * ALIGNMENT;

export class BlockRanges {
    #blockSize;
    #make;
    #unmake;
    #keepSpare;
    #blocks = [];
    #spare = null;

    /**
     * - blockSize:              the bytes of a shared block
     * - make(size, dedicated):  a new block of `size` bytes: { size, address (a bigint: where its
     *                           memory starts), mapped (an ArrayBuffer over it, or null), ... }
     *                           with whatever else its maker keeps; it throws where there is no
     *                           memory for it
     * - unmake(block):          frees a block
     * - spare:                  true to keep the largest dedicated block let go of
     */
    constructor({ blockSize, make, unmake, spare = false }) {
        this.#blockSize = blockSize;
        this.#make = make;
        this.#unmake = unmake;
        this.#keepSpare = spare;
    }

    /**
     * A range of at least `bytes`: { block, offset, size, address, mapped } (mapped: a Uint8Array
     * over the range, where the block is mapped).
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
        if (empty && block.dedicated && this.#keepSpare && (this.#spare === null || this.#spare.size <= block.size)) {
            if (this.#spare !== null) {
                this.#destroyBlock(this.#spare);
            }
            this.#spare = block;
        } else if (empty && (block.dedicated || this.#blocks.filter((each) => !each.dedicated).length > 1)) {
            this.#destroyBlock(block);
        }
    }

    // The bytes the blocks hold.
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
        return { block, offset, size, "address": block.address + BigInt(offset), mapped };
    }

    #newBlock(size, dedicated) {
        const block = this.#make(size, dedicated);
        block.dedicated = dedicated;
        block.free = [{ "offset": 0, size }];
        this.#blocks.push(block);
        return block;
    }

    #destroyBlock(block) {
        this.#blocks.splice(this.#blocks.indexOf(block), 1);
        this.#unmake(block);
        block.mapped = null;
    }
}
