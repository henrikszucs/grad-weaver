// The device of the "webgpu" backend: one GPUDevice, with the memory, transfers, pipelines and
// dispatches that executables use. Kernels only queue work: it is recorded (commands.js) until
// submit() sends it, checks it for errors (error-scopes.js) and resolves the reads queued since
// the last submit. buffers.js converts values on their way into buffers and back. The GPUDevice
// is the device's own, or the application's (the `device` option), which it leaves open.

import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../../errors.js";
import { layoutOf, NATIVE, storageDTypeOf } from "../dtypes/index.js";
import { bytesToWrite, finishRead, MAP_MODE_READ, paddedSize, USAGE_COPY_DST, USAGE_COPY_SRC, USAGE_MAP_READ, USAGE_STORAGE } from "./buffers.js";
import { Commands } from "./commands.js";
import { ErrorScopes } from "./error-scopes.js";
import { Pipelines } from "./pipelines.js";

// Staging buffers of one size that the device keeps for reads, at most: enough for the reads of
// two steps in flight.
const KEPT_STAGING = 4;

// Products are spread over at least this many workgroups where their sizes allow (shaders/
// tiled.js), enough to keep a large GPU busy: WebGPU does not tell how many a GPU runs at once.
const PARALLEL_WORKGROUPS = 256;

export class WebGpuDevice {
    // Buffers are GPU memory, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    // The dtypes the device calculates in; others are widened to them (see dtypes/).
    dtypes = NATIVE;
    features;
    // The GPU's name, as its adapter gives it (gw.backend.listResources()).
    name;
    // What shaders are built for: { f16, maxWorkgroups, parallelWorkgroups }.
    target;
    #resource;
    #gpu;
    // True where the GPUDevice is the device's own, to destroy with it.
    #own;
    // buffer -> its size, for gw.memory()
    #buffers = new Map();
    #destroyed = false;
    #lost = null;
    // The work recorded since the last submit, and the error scopes that check it.
    #commands;
    #scopes;
    // Reads queued since the last submit: { staging, dtype, count, resolve, reject }.
    #reads = [];
    // The compute pipelines, by their source (pipelines.js).
    #pipelines;
    // Size -> staging buffers for reads, mapped and unmapped again, kept for the next reads.
    #staging = new Map();

    constructor(resource, gpu, features, name = "GPU", { own = true } = {}) {
        this.#resource = resource;
        this.#gpu = gpu;
        this.#own = own;
        this.name = name;
        this.features = new Set(features);
        this.target = Object.freeze({
            "f16": this.features.has("shader-f16") && typeof Float16Array === "function",
            "maxWorkgroups": gpu.limits.maxComputeWorkgroupsPerDimension,
            "parallelWorkgroups": PARALLEL_WORKGROUPS
        });
        gpu.lost.then((info) => {
            if (!this.#destroyed) {
                this.#lost = info?.message || "the GPU device was lost";
            }
        });
        this.#commands = new Commands(gpu);
        this.#scopes = new ErrorScopes(gpu, resource, !own);
        this.#pipelines = new Pipelines(gpu, this.#scopes, resource);
    }

    // False once the resource was removed or the device was lost.
    get alive() {
        return !this.#destroyed && this.#lost === null;
    }

    // The most buffers one kernel can bind: fused groups are split to fit.
    get maxBindings() {
        return this.#gpu.limits.maxStorageBuffersPerShaderStage;
    }

    // True if the device can hold the dtype, natively or widened.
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

    allocate(byteLength) {
        this.#requireAlive();
        const size = paddedSize(byteLength);
        if (size > this.#gpu.limits.maxBufferSize || size > this.#gpu.limits.maxStorageBufferBindingSize) {
            throw new OutOfMemoryError(this.#resource, byteLength);
        }
        const buffer = this.#scopes.run(() => this.#gpu.createBuffer({ size, "usage": USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST }));
        this.#buffers.set(buffer, size);
        trackBytes(this.#resource, size);
        return buffer;
    }

    free(buffer) {
        const size = this.#buffers.get(buffer);
        if (size !== undefined) {
            this.#buffers.delete(buffer);
            untrackBytes(this.#resource, size);
            buffer.destroy();
        }
    }

    // Writes host values of a dtype (its typed array) into a buffer, in the type the device
    // stores it in. The write happens on the device's queue, before any work that is submitted
    // later, so work queued but not yet sent is sent first.
    write(buffer, values, dtype) {
        this.#requireAlive();
        if (values.length === 0) {
            return;
        }
        const data = bytesToWrite(values, dtype, this.target);
        this.#scopes.run(() => {
            this.#commands.flush();
            this.#gpu.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
        });
    }

    // Queues a read of `count` elements of a dtype. Resolves to them, in the dtype's typed
    // array, after the next submit().
    read(buffer, dtype, count) {
        this.#requireAlive();
        const size = paddedSize(count * layoutOf(dtype, this.target).bytes);
        const staging = this.#staging.get(size)?.pop() ?? this.#scopes.run(() => this.#gpu.createBuffer({ size, "usage": USAGE_MAP_READ | USAGE_COPY_DST }));
        this.#commands.endPass();
        this.#scopes.open();
        this.#commands.encoder().copyBufferToBuffer(buffer, 0, staging, 0, size);
        return new Promise((resolve, reject) => this.#reads.push({ staging, size, dtype, count, resolve, reject }));
    }

    // Queues a copy of `byteLength` bytes from one buffer, from `sourceOffset` on, to another,
    // from `targetOffset` on; with offsets, all three are multiples of 4.
    copy(source, target, byteLength, sourceOffset = 0, targetOffset = 0) {
        this.#requireAlive();
        this.#commands.endPass();
        this.#scopes.open();
        this.#commands.encoder().copyBufferToBuffer(source, sourceOffset, target, targetOffset, sourceOffset + targetOffset === 0 ? paddedSize(byteLength) : byteLength);
    }

    // The compute pipeline of a WGSL source, compiled once per device, in the background: a
    // handle, usable once compiled() has resolved (see pipelines.js).
    pipeline(source) {
        this.#requireAlive();
        return this.#pipelines.get(source);
    }

    // Resolves once the pipelines asked for so far have compiled (or failed to).
    compiled() {
        return this.#pipelines.compiled();
    }

    bindGroup(handle, buffers) {
        return this.#scopes.run(() => this.#gpu.createBindGroup({
            "layout": this.#pipelines.of(handle).getBindGroupLayout(0),
            "entries": buffers.map((buffer, binding) => ({ binding, "resource": { buffer } }))
        }));
    }

    // Queues a run of a pipeline (a handle from pipeline()) over a grid of workgroups.
    dispatch(handle, bindGroup, [x, y, z]) {
        this.#requireAlive();
        const pipeline = this.#pipelines.of(handle);
        this.#scopes.open();
        const pass = this.#commands.pass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(x, y, z);
    }

    /**
     * Sends the queued work. Resolves when the device has run it and every queued read has
     * its values; rejects with the first error the device reported for the work.
     */
    async submit() {
        this.#requireAlive();
        this.#scopes.run(() => this.#commands.flush());
        const reads = this.#reads;
        this.#reads = [];
        const checked = this.#scopes.close();
        const mapped = reads.map((read) => read.staging.mapAsync(MAP_MODE_READ).then(() => {
            try {
                finishRead(read, this.target);
            } catch (error) {
                read.staging.destroy();
                throw error;
            }
            this.#keepStaging(read);
        }, (error) => {
            read.staging.destroy();
            throw error;
        }));
        try {
            await Promise.all([checked, ...mapped]);
        } catch (error) {
            const failure = this.alive ? error : new ResourceLostError(this.#resource, this.#lost ?? "it was removed");
            reads.forEach((read) => read.reject(failure));
            throw failure;
        }
    }

    // Keeps the staging buffer of a finished read for another read, or destroys it.
    #keepStaging({ staging, size }) {
        const kept = this.#staging.get(size) ?? [];
        if (this.#destroyed || kept.length >= KEPT_STAGING) {
            staging.destroy();
            return;
        }
        kept.push(staging);
        this.#staging.set(size, kept);
    }

    destroy() {
        this.#destroyed = true;
        for (const buffer of [...this.#buffers.keys()]) {
            this.free(buffer);
        }
        this.#reads.forEach((read) => read.reject(new ResourceLostError(this.#resource, "it was removed")));
        this.#reads = [];
        [...this.#staging.values()].flat().forEach((staging) => staging.destroy());
        this.#staging.clear();
        this.#pipelines.clear();
        this.#commands.discard();
        if (this.#own) {
            this.#gpu.destroy();
        }
    }

    #requireAlive() {
        if (this.#destroyed) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
        if (this.#lost !== null) {
            throw new ResourceLostError(this.#resource, this.#lost);
        }
    }
}
