// The device of the "vulkan" backend: one VkDevice, with the memory, transfers, pipelines and
// dispatches that executables use (backend/interface.js). Its buffers are ranges of blocks of
// device memory (memory.js), reached by kernels at their addresses; work is recorded until
// submit() sends it (commands.js); transfers go through staging memory (transfers.js). A device
// that Vulkan reports lost stays lost: every call throws a ResourceLostError, and the resource is
// added again.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../../errors.js";
import { layoutOf, nativeDTypes, storageDTypeOf } from "../dtypes.js";
import { Commands } from "./commands.js";
import { Blocks, DEVICE_LOCAL, HOST_VISIBLE } from "./memory.js";
import { Pipelines } from "./pipelines.js";
import { Transfers } from "./transfers.js";

// Device memory in blocks of 64 MiB; a buffer of more than half of one has a block of its own.
const BLOCK = 64 * 2 ** 20;

// The push constants of a kernel: as many as the device has, up to 256 bytes (Vulkan promises
// 128). Each buffer of a kernel takes 8 bytes of them (its address); 16 are kept for its sizes.
const PUSH_BYTES = 256;
const KEPT_BYTES = 16;

// Buffer sizes are multiples of 4 bytes, and never 0, as on WebGPU.
const paddedSize = (byteLength) => Math.max(4, Math.ceil(byteLength / 4) * 4);

export class VulkanDevice {
    // Buffers are GPU memory, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    dtypes;
    features;
    name;
    // What kernels are made for: { float64, float16, int16, int8, pushBytes, subgroupSize,
    // maxWorkgroups, and the float controls by width: signedZeroInfNanPreserve, denormPreserve,
    // roundingModeRTE }.
    target;
    #resource;
    #context;
    #memory;
    #commands;
    #transfers;
    #pipelines;
    // buffer -> its bytes, for gw.memory(); and the buffers freed, refused afterwards.
    #sizes = new Map();
    #freed = new WeakSet();
    #destroyed = false;
    #lost = null;

    /**
     * - context:  { driver, instance, device, physical, resource }: Vulkan, the opened device's
     *             handle and its physical device (properties.js)
     * - features: the optional features it was opened with (open.js)
     */
    constructor(context, features) {
        this.#context = context;
        this.#resource = context.resource;
        const { physical } = context;
        this.name = physical.name;
        this.features = new Set(features);
        const pushBytes = Math.min(PUSH_BYTES, physical.limits.maxPushConstantsSize);
        this.target = Object.freeze({
            ...Object.fromEntries(["float64", "float16", "int16", "int8"].map((name) => [name, this.features.has(name)])),
            pushBytes,
            "subgroupSize": physical.subgroupSize,
            "maxWorkgroups": physical.limits.maxComputeWorkGroupCount[0],
            "signedZeroInfNanPreserve": physical.signedZeroInfNanPreserve,
            "denormPreserve": physical.denormPreserve,
            "roundingModeRTE": physical.roundingModeRTE
        });
        this.dtypes = nativeDTypes(this.target);
        this.#commands = new Commands(context, (reason) => {
            this.#lost ??= reason;
        });
        this.#memory = new Blocks(context, { "required": DEVICE_LOCAL, "avoided": HOST_VISIBLE }, BLOCK);
        this.#transfers = new Transfers(context, this.#commands, this.target);
        this.#pipelines = new Pipelines(context, pushBytes);
    }

    // False once the resource was removed or the device was lost.
    get alive() {
        return !this.#destroyed && this.#lost === null;
    }

    // The most buffers one kernel can take: their addresses fill its push constants.
    get maxBindings() {
        return (this.target.pushBytes - KEPT_BYTES) / 8;
    }

    // True if the device can hold the dtype, in itself or widened.
    canStore(dtype) {
        return layoutOf(dtype, this.target) !== null;
    }

    // The dtype the device stores a dtype in: itself if native, a wider one if widened.
    storageDType(dtype) {
        return storageDTypeOf(dtype, this.target);
    }

    // Bytes that `count` elements of a dtype take on this device.
    byteLength(dtype, count) {
        return paddedSize(count * layoutOf(dtype, this.target).bytes);
    }

    // A buffer: { block, offset, size, address } (memory.js), counted in gw.memory().
    allocate(byteLength) {
        this.#requireAlive();
        const size = paddedSize(byteLength);
        const { maxBufferSize, maxMemoryAllocationSize } = this.#context.physical.limits;
        if (BigInt(size) > maxBufferSize || BigInt(size) > maxMemoryAllocationSize) {
            throw new OutOfMemoryError(this.#resource, byteLength, { "reason": `${this.name} holds no buffer that large` });
        }
        requireRoom(this.#resource, size);
        const buffer = this.#memory.allocate(size);
        this.#sizes.set(buffer, size);
        trackBytes(this.#resource, size);
        return buffer;
    }

    // The bytes a buffer of this device takes, as allocate() made it; 0 for one that is not its.
    allocatedBytes(buffer) {
        return this.#sizes.get(buffer) ?? 0;
    }

    // Frees a buffer once. Work recorded before may still use it: work recorded after is ordered
    // after that (commands.js), so its memory may be given out again at once.
    free(buffer) {
        const size = this.#sizes.get(buffer);
        if (size !== undefined) {
            this.#sizes.delete(buffer);
            this.#freed.add(buffer);
            untrackBytes(this.#resource, size);
            if (!this.#destroyed) {
                this.#memory.release(buffer);
            }
        }
    }

    // Writes host values of a dtype (its typed array) into a buffer, after the work recorded so far.
    write(buffer, values, dtype) {
        this.#requireAlive();
        this.#requireLive(buffer);
        if (values.length > 0) {
            this.#transfers.write(buffer, values, dtype);
        }
    }

    // Queues a read of `count` elements of a dtype. Resolves to them, in the dtype's typed
    // array, after the next submit().
    read(buffer, dtype, count) {
        this.#requireAlive();
        this.#requireLive(buffer);
        return this.#transfers.read(buffer, dtype, count);
    }

    // Queues a copy of `byteLength` bytes from one buffer, from `sourceOffset` on, to another,
    // from `targetOffset` on.
    copy(source, target, byteLength, sourceOffset = 0, targetOffset = 0) {
        this.#requireAlive();
        this.#requireLive(source, target);
        const size = sourceOffset + targetOffset === 0 ? Math.min(paddedSize(byteLength), source.size, target.size) : byteLength;
        this.#commands.copy(source.block.buffer, source.offset + sourceOffset, target.block.buffer, target.offset + targetOffset, size);
    }

    // The compute pipeline of a SPIR-V module (a Uint32Array), made once while the device keeps
    // it: a handle for dispatch(). It is made as it is asked for, so the device has no compiled().
    pipeline(words) {
        this.#requireAlive();
        return this.#pipelines.get(words);
    }

    // Queues a run of a pipeline over a grid of workgroups, with its push constants (bytes).
    dispatch(handle, constants, [x, y, z]) {
        this.#requireAlive();
        this.#commands.dispatch(handle, constants, [x, y, z]);
    }

    /**
     * Sends the queued work. Resolves once every queued read has its values; without a read,
     * once the work is sent. Rejects with a ResourceLostError where the device is lost.
     */
    async submit() {
        this.#requireAlive();
        const reads = this.#transfers.take();
        let value;
        try {
            value = this.#commands.submit();
        } catch (error) {
            const failure = this.alive ? error : this.#lostError();
            this.#transfers.fail(reads, failure);
            throw failure;
        }
        if (reads.length === 0) {
            return;
        }
        try {
            await this.#commands.until(value);
        } catch (error) {
            const failure = this.alive ? error : this.#lostError();
            this.#transfers.fail(reads, failure);
            throw failure;
        }
        this.#transfers.finish(reads);
    }

    // Gives up the work recorded since the last submit, unsent; its reads reject with `reason`.
    abandon(reason = new Error(`Work on resource "${this.#resource}" was given up before it was sent.`)) {
        this.#transfers.abandon(reason);
        this.#commands.discard();
    }

    destroy() {
        if (this.#destroyed) {
            return;
        }
        this.#destroyed = true;
        const { driver: { vk }, device } = this.#context;
        // What runs on the GPU still may use the memory: the device stops it first.
        vk.vkDeviceWaitIdle(device);
        const removed = new ResourceLostError(this.#resource, "it was removed");
        this.#transfers.abandon(removed);
        this.#commands.discard();
        for (const buffer of [...this.#sizes.keys()]) {
            this.free(buffer);
        }
        this.#commands.destroy(removed);
        this.#pipelines.destroy();
        this.#transfers.destroy();
        this.#memory.destroy();
        vk.vkDestroyDevice(device, null);
    }

    #lostError() {
        return new ResourceLostError(this.#resource, this.#destroyed ? "it was removed" : this.#lost);
    }

    #requireAlive() {
        if (!this.alive) {
            throw this.#lostError();
        }
    }

    // Throws if one of `buffers` was freed: work would use memory that is no more.
    #requireLive(...buffers) {
        if (buffers.some((buffer) => this.#freed.has(buffer))) {
            throw new Error(`A buffer of resource "${this.#resource}" was used after it was freed: a tensor is disposed only after the work that reads it has ended.`);
        }
    }
}
