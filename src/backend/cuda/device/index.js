// The device of the "cuda" backend: a GPU's primary context and one stream, with the memory,
// transfers, modules and launches that executables use (backend/interface.js). Its buffers are
// ranges of blocks of device memory (memory.js), reached by kernels at their addresses; work is
// queued on the stream as it is asked for, and submit() records an event to wait for
// (stream.js); transfers go through pinned staging memory (transfers.js); every call into the
// driver is made in its context (context.js). A device whose context CUDA reports unusable stays
// lost: every call throws a ResourceLostError, and the resource is added again.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../../errors.js";
import { layoutOf, NATIVE_DTYPES, storageDType } from "../dtypes.js";
import { Context } from "./context.js";
import { deviceMemory } from "./memory.js";
import { Modules } from "./modules.js";
import { Stream } from "./stream.js";
import { Transfers } from "./transfers.js";

// Device memory in blocks of 64 MiB; a buffer of more than half of one has a block of its own.
const BLOCK = 64 * 2 ** 20;
// The buffers one kernel takes: its parameters, of up to 4 KiB, hold their addresses.
const MAX_BINDINGS = 256;

// Buffer sizes are multiples of 4 bytes, and never 0, as on the other GPUs.
const paddedSize = (byteLength) => Math.max(4, Math.ceil(byteLength / 4) * 4);

export class CudaDevice {
    // Buffers are GPU memory, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    dtypes = NATIVE_DTYPES;
    // Every dtype in its own width (../dtypes.js).
    features = new Set(["float64", "float16", "int16", "int8"]);
    maxBindings = MAX_BINDINGS;
    name;
    // What kernels are made for: { capability, multiprocessors, warpSize, sharedPerBlock,
    // sharedPerBlockOptIn, maxThreadsPerBlock, maxGridX, isa } (isa: the newest PTX ISA a kernel may use).
    target;
    #resource;
    #context;
    #gpu;
    #memory;
    #stream;
    #transfers;
    #modules;
    #sizes = new Map();
    #freed = new WeakSet();
    #destroyed = false;
    #lost = null;

    /**
     * - driver:   the driver (../driver/index.js)
     * - gpu:      the GPU (instance.js listGpus())
     * - resource: the resource's id
     * - isa:      the newest PTX ISA its kernels may use, the driver's or a lower cap
     */
    constructor({ driver, gpu, resource, isa }) {
        this.#gpu = gpu;
        this.#resource = resource;
        this.name = gpu.name;
        const { capability, multiprocessors, warpSize, sharedPerBlock, sharedPerBlockOptIn, maxThreadsPerBlock, maxGridX } = gpu;
        this.target = Object.freeze({ capability, multiprocessors, warpSize, sharedPerBlock, sharedPerBlockOptIn, maxThreadsPerBlock, maxGridX, isa });
        const lose = (reason) => {
            this.#lost ??= reason;
        };
        this.#context = new Context(driver, gpu, resource, lose);
        try {
            this.#context.enter();
            this.#stream = new Stream(this.#context, lose);
            this.#memory = deviceMemory(this.#context, BLOCK);
            this.#transfers = new Transfers(this.#context, this.#stream);
            this.#modules = new Modules(this.#context);
        } catch (error) {
            this.#context.release();
            throw error;
        }
    }

    // False once the resource was removed or the device was lost.
    get alive() {
        return !this.#destroyed && this.#lost === null;
    }

    // The bytes of the largest buffer the GPU holds: its memory.
    get largestBuffer() {
        return this.#gpu.memory;
    }

    // True if the device can hold the dtype (every dtype the GPUs hold).
    canStore(dtype) {
        return layoutOf(dtype) !== null;
    }

    // The dtype the device stores a dtype in: itself if native, a wider one if widened.
    storageDType(dtype) {
        return storageDType(dtype);
    }

    // Bytes that `count` elements of a dtype take on this device.
    byteLength(dtype, count) {
        return paddedSize(count * layoutOf(dtype).bytes);
    }

    // A buffer: { block, offset, size, address } (memory.js), counted in gw.memory().
    allocate(byteLength) {
        this.#requireAlive();
        const size = paddedSize(byteLength);
        if (size > this.largestBuffer) {
            throw new OutOfMemoryError(this.#resource, byteLength, { "reason": `${this.name} holds no buffer that large` });
        }
        requireRoom(this.#resource, size);
        const buffer = this.#call(() => this.#memory.allocate(size));
        this.#sizes.set(buffer, size);
        trackBytes(this.#resource, size);
        return buffer;
    }

    // The bytes a buffer of this device takes, as allocate() made it; 0 for one that is not its.
    allocatedBytes(buffer) {
        return this.#sizes.get(buffer) ?? 0;
    }

    // Frees a buffer once. Work queued before may still use it: work queued after runs after
    // that, on the one stream, so its memory may be given out again at once.
    free(buffer) {
        const size = this.#sizes.get(buffer);
        if (size !== undefined) {
            this.#sizes.delete(buffer);
            this.#freed.add(buffer);
            untrackBytes(this.#resource, size);
            if (!this.#destroyed) {
                this.#call(() => this.#memory.release(buffer));
            }
        }
    }

    // Writes host values of a dtype (its typed array) into a buffer, after the work queued so far.
    write(buffer, values, dtype) {
        this.#requireAlive();
        this.#requireLive(buffer);
        if (values.length > 0) {
            this.#call(() => this.#transfers.write(buffer, values, dtype));
        }
    }

    // Queues a read of `count` elements of a dtype. Resolves to them, in the dtype's typed
    // array, after the next submit().
    read(buffer, dtype, count) {
        this.#requireAlive();
        this.#requireLive(buffer);
        return this.#call(() => this.#transfers.read(buffer, dtype, count));
    }

    // Queues a copy of `byteLength` bytes from one buffer, from `sourceOffset` on, to another,
    // from `targetOffset` on.
    copy(source, target, byteLength, sourceOffset = 0, targetOffset = 0) {
        this.#requireAlive();
        this.#requireLive(source, target);
        const size = sourceOffset + targetOffset === 0 ? Math.min(paddedSize(byteLength), source.size, target.size) : byteLength;
        this.#call(() => this.#stream.check(this.#context.driver.cu.copyOnDevice(target.address + BigInt(targetOffset), source.address + BigInt(sourceOffset), BigInt(size), this.#stream.handle), "cuMemcpyDtoDAsync_v2"));
    }

    // The kernel `name` of a module of PTX, compiled once while the device lives: a handle for
    // launch(). The driver compiles it as it is asked for, so the device has no compiled().
    kernel(source, name) {
        this.#requireAlive();
        return this.#call(() => this.#modules.kernel(source, name));
    }

    // Queues a launch of a kernel over a grid of blocks of threads, its parameters 64-bit values
    // (bigints: the buffers' addresses, sizes), and `shared` bytes of dynamic shared memory.
    launch(kernel, grid, block, parameters, shared = 0) {
        this.#requireAlive();
        this.#call(() => this.#modules.launch(this.#stream, kernel, grid, block, parameters, shared));
    }

    /**
     * Records the end of the queued work. Resolves once every queued read has its values; without
     * a read, at once. Rejects with a ResourceLostError where the device is lost.
     */
    async submit() {
        this.#requireAlive();
        const reads = this.#transfers.take();
        let value;
        try {
            value = this.#call(() => this.#stream.submit());
            if (reads.length > 0) {
                await this.#stream.until(value);
            }
        } catch (error) {
            const failure = this.alive ? error : this.#lostError();
            this.#transfers.fail(reads, failure);
            throw failure;
        }
        this.#transfers.finish(reads);
    }

    // Gives up the reads queued since the last submit, which reject with `reason`; the work itself
    // is queued already, and runs.
    abandon(reason = new Error(`Work on resource "${this.#resource}" was given up before it was sent.`)) {
        this.#transfers.abandon(reason);
    }

    destroy() {
        if (this.#destroyed) {
            return;
        }
        this.#destroyed = true;
        this.#context.enter();
        // What runs on the GPU still may use the memory: the device waits for it first.
        this.#context.driver.cu.synchronizeContext();
        const removed = new ResourceLostError(this.#resource, "it was removed");
        this.#transfers.abandon(removed);
        for (const buffer of [...this.#sizes.keys()]) {
            this.free(buffer);
        }
        this.#stream.destroy(removed);
        this.#modules.destroy();
        this.#transfers.destroy();
        this.#memory.destroy();
        this.#context.release();
    }

    // Runs a call into the driver in the device's context (context.js); one that lost it throws
    // the device's ResourceLostError.
    #call(action) {
        try {
            return this.#context.call(action);
        } catch (error) {
            throw this.alive ? error : this.#lostError();
        }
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
