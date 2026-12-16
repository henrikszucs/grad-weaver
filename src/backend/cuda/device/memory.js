// Memory of a "cuda" device in blocks (../../gpu/blocks.js), of which buffers are ranges: device
// memory from cuMemAlloc, whose ranges kernels and copies reach by their addresses; and pinned
// host memory from cuMemHostAlloc, seen from JavaScript without a copy, which copies between the
// host and the device run from asynchronously (transfers.js). cuMemAlloc and cuMemFree wait for
// the GPU, so blocks are kept rather than made for each buffer; before a block is freed, the
// launches the stream holds are sent (`beforeFree`), which may use it. The device's context must be
// current where a block is made or freed (device/index.js).

import { OutOfMemoryError } from "../../../errors.js";
import { BlockRanges } from "../../gpu/blocks.js";
import { cell } from "../driver/index.js";
import { check, CUDA_ERROR_OUT_OF_MEMORY } from "../driver/results.js";

// cuMemHostAlloc's flags: write-combined memory, which the host writes fast and reads slowly,
// for uploads.
const WRITE_COMBINED = 0x4;

/**
 * Device memory: ranges { block, offset, size, address }. `context` is { driver, resource, name }
 * of the device; `beforeFree()` runs before a block is given back.
 */
export function deviceMemory({ driver: { cu }, resource, name }, blockSize, beforeFree) {
    return new BlockRanges({
        blockSize,
        "make": (size) => {
            const address = cell(BigUint64Array);
            const result = cu.allocate(address, BigInt(size));
            if (result === CUDA_ERROR_OUT_OF_MEMORY) {
                throw new OutOfMemoryError(resource, size, { "reason": `${name} has no free block of ${size} bytes` });
            }
            check(result, "cuMemAlloc_v2");
            return { size, "address": address[0], "mapped": null };
        },
        "unmake": (block) => {
            beforeFree();
            cu.free(block.address);
        }
    });
}

/**
 * Pinned host memory, for transfers: ranges { block, offset, size, address, mapped } (mapped: a
 * Uint8Array over the range). `upload`: write-combined, for the host to write.
 */
export function hostMemory({ driver: { cu, memoryAt }, resource }, blockSize, upload) {
    return new BlockRanges({
        blockSize,
        "spare": true,
        "make": (size) => {
            const address = cell(BigUint64Array);
            const result = cu.allocateHost(address, BigInt(size), upload ? WRITE_COMBINED : 0);
            if (result === CUDA_ERROR_OUT_OF_MEMORY) {
                throw new OutOfMemoryError(resource, size, { "reason": `the host has no ${size} bytes of pinned memory for a transfer` });
            }
            check(result, "cuMemHostAlloc");
            return { size, "address": address[0], "mapped": memoryAt(address[0], size) };
        },
        "unmake": (block) => cu.freeHost(block.address)
    });
}
