// The device of the "vulkan" backend: one VkDevice, with the memory, transfers, pipelines and
// dispatches that executables use (backend/interface.js). Its buffers are ranges of blocks of
// device memory (memory.js), reached by kernels at their addresses; work is recorded until
// submit() sends it (commands.js; a submit that waits for nothing gathers it: gathering.js), whose
// reads are resolved once the GPU has written the submit's number into a word of host memory
// (waits.js); transfers go through staging memory (transfers.js). A device that Vulkan reports lost
// stays lost: every call throws a ResourceLostError, and the resource is added again.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../../errors.js";
import { layoutOf, nativeDTypes, storageDTypeOf } from "../dtypes.js";
import { Commands } from "./commands.js";
import { Gathering } from "./gathering.js";
import { Blocks, DEVICE_LOCAL, HOST_VISIBLE } from "./memory.js";
import { Pipelines } from "./pipelines.js";
import { targetOf } from "./target.js";
import { Transfers } from "./transfers.js";

// Device memory in blocks of 64 MiB; a buffer of more than half of one has a block of its own.
const BLOCK = 64 * 2 ** 20;

// Bytes of a kernel's push constants kept for its sizes (target.js): the rest are addresses.
const KEPT_BYTES = 16;

// Buffer sizes are multiples of 4 bytes, and never 0, as on WebGPU.
const paddedSize = (byteLength) => Math.max(4, Math.ceil(byteLength / 4) * 4);

export class VulkanDevice {
    // Buffers are GPU memory, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    dtypes;
    features;
    name;
    // What kernels are made for (target.js).
    target;
    // A tool's timing of each dispatch, or null (timestamps.js), set before the plans it times are made.
    timing = null;
    // False to resolve reads once Vulkan's semaphore tells their submit has run, as Vulkan promises,
    // not once the GPU has written its number (waits.js): a test's, beside the word.
    endsByWord = true;
    #resource;
    #context;
    #memory;
    #commands;
    #gathering;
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
        this.target = targetOf(physical, this.features);
        this.dtypes = nativeDTypes(this.target);
        this.#commands = new Commands(context, (reason) => (this.#lost ??= reason), () => this.timing, () => this.endsByWord);
        this.#gathering = new Gathering(this.#commands, () => this.alive);
        this.#memory = new Blocks(context, { "required": DEVICE_LOCAL, "avoided": HOST_VISIBLE }, BLOCK, (release) => this.#commands.afterWork(release));
        this.#transfers = new Transfers(context, this.#commands, this.target);
        this.#pipelines = new Pipelines(context, this.target.pushBytes);
    }

    // False once the resource was removed or Vulkan reported the device lost; then `reason` says which.
    get alive() {
        return this.reason === null;
    }

    get reason() {
        return this.#destroyed ? "it was removed" : this.#lost;
    }

    // The most buffers one kernel can take: their addresses fill its push constants.
    get maxBindings() {
        return (this.target.pushBytes - KEPT_BYTES) / 8;
    }

    // The bytes of the largest buffer the GPU holds (lavapipe's are 2 GiB, a GPU's often more).
    get largestBuffer() {
        const { maxBufferSize, maxMemoryAllocationSize } = this.#context.physical.limits;
        return Number(maxBufferSize < maxMemoryAllocationSize ? maxBufferSize : maxMemoryAllocationSize);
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
        if (size > this.largestBuffer) {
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
    // after that (commands.js), so its memory may be given out again at once; a block it leaves
    // empty is destroyed only once that work has run (memory.js).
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

    // Queues a read of `count` elements of a dtype: its typed array (its codes with `codes`), after the next submit().
    read(buffer, dtype, count, codes) {
        this.#requireAlive();
        this.#requireLive(buffer);
        return this.#transfers.read(buffer, dtype, count, codes);
    }

    // Queues a copy of `byteLength` bytes from a buffer (from `sourceOffset`) to another (from `targetOffset`).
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

    // Queues a run of a pipeline over a grid of workgroups, with its push constants (bytes, an
    // ArrayBuffer of their own); `access`: { reads, writes }, the `range`s it reads and writes, so
    // that it needs a barrier only after work on them (hazards.js), else after all work before it.
    dispatch(handle, constants, grid, access) {
        this.#requireAlive();
        this.#commands.dispatch(handle, constants, grid, access);
    }

    /**
     * Sends the queued work. Resolves once every queued read has its values; without a read, once
     * the work is sent, or gathered where nothing waits for it (`wait` false: gathering.js).
     * Rejects with a ResourceLostError where the device is lost.
     */
    async submit(wait = true) {
        this.#requireAlive();
        const reads = this.#transfers.take();
        if (!wait && reads.length === 0) {
            return this.#gathering.add();
        }
        try {
            const value = this.#gathering.submit(reads.length > 0);
            if (reads.length > 0) {
                await this.#commands.until(value);
            }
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
        return new ResourceLostError(this.#resource, this.reason);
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
