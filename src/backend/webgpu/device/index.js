// The device of the "webgpu" backend: one GPUDevice, with the memory, transfers, pipelines and
// dispatches that executables use. Kernels only queue work: it is recorded (commands.js) until
// submit() sends it, checks it for errors (error-scopes.js) and resolves the reads queued since
// the last submit. buffers.js converts values on their way into buffers and back; allocations.js
// keeps the buffers. The GPUDevice is the device's own, or the application's (the `device`
// option), which it leaves open.

import { ResourceLostError } from "../../../errors.js";
import { layoutOf, NATIVE, storageDTypeOf } from "../dtypes.js";
import { Allocations } from "./allocations.js";
import { BufferCopies } from "./buffer-copies.js";
import { bytesToWrite, paddedSize } from "./buffers.js";
import { Commands } from "./commands.js";
import { ErrorScopes } from "./error-scopes.js";
import { Nudges } from "./nudges.js";
import { PIPELINE_LIMIT, Pipelines } from "./pipelines.js";
import { Pixels } from "./pixels.js";
import { Reads } from "./reads.js";

// Products are spread over at least this many workgroups where their sizes allow (shaders/
// tiled.js), enough to keep a large GPU busy: WebGPU does not tell how many a GPU runs at once.
const PARALLEL_WORKGROUPS = 256;

export class WebGpuDevice {
    // Buffers are GPU memory, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    // The dtypes the device calculates in; others are widened to them (see dtypes.js).
    dtypes = NATIVE;
    features;
    // The GPU's name, as its adapter gives it (gw.backend.listResources()).
    name;
    // Images into tensors and back (pixels.js); tensors and the application's GPUBuffers (buffer-copies.js).
    pixels;
    bufferCopies;
    // What shaders are built for: { f16, maxWorkgroups, parallelWorkgroups, shuffles, subgroupSize,
    // sharedPerBlock }.
    target;
    // The most pipelines kept by their source (pipelines.js), and the most structures of source
    // whose numbers kernels remember (kernels/batch-sizes.js); a test makes it small.
    pipelineLimit;
    // A tool's timing of each dispatch, or null (commands.js), set before the plans it times are made.
    timing = null;
    #resource;
    #gpu;
    // True where the GPUDevice is the device's own, to destroy with it.
    #own;
    // The buffers allocated, and those freed (allocations.js).
    #buffers;
    #destroyed = false;
    #lost = null;
    // The work recorded since the last submit, and the error scopes that check it.
    #commands;
    #scopes;
    // The reads queued since the last submit, and their staging buffers (reads.js); what keeps
    // the queue moving while they wait (nudges.js).
    #reads;
    #nudges;
    // The compute pipelines, by their source (pipelines.js).
    #pipelines;

    /**
     * The device of `gpu`, a GPUDevice made with `features` (those of the backend's options it has)
     * for `resource`. `subgroupSize`: the least size of its subgroups (its adapter's info), where
     * `gpu` does not tell it (GPUDevice.adapterInfo).
     */
    constructor(resource, gpu, features, name = "GPU", { own = true, pipelineLimit = PIPELINE_LIMIT, subgroupSize = gpu.adapterInfo?.subgroupMinSize ?? 0 } = {}) {
        this.#resource = resource;
        this.#gpu = gpu;
        this.#own = own;
        this.pipelineLimit = pipelineLimit;
        this.name = name;
        this.features = new Set(features);
        this.target = Object.freeze({
            "f16": this.features.has("shader-f16") && typeof Float16Array === "function",
            "maxWorkgroups": gpu.limits.maxComputeWorkgroupsPerDimension,
            "parallelWorkgroups": PARALLEL_WORKGROUPS,
            // Whether its subgroups shuffle, their least size, and the workgroup memory a kernel may
            // take: what attention by tiles needs (shaders/attention-tiles.js).
            "shuffles": this.features.has("subgroups"),
            "subgroupSize": this.features.has("subgroups") ? subgroupSize ?? 0 : 0,
            "sharedPerBlock": gpu.limits.maxComputeWorkgroupStorageSize
        });
        gpu.lost.then((info) => {
            if (!this.#destroyed) {
                this.#lost = info?.message || "the GPU device was lost";
            }
        });
        this.#commands = new Commands(gpu, () => this.timing);
        this.#scopes = new ErrorScopes(gpu, resource, !own);
        this.#buffers = new Allocations(gpu, resource, { "scopes": this.#scopes, "commands": this.#commands });
        this.#pipelines = new Pipelines(gpu, this.#scopes, resource, pipelineLimit);
        this.#reads = new Reads(gpu, this.#commands, this.#scopes, this.target);
        this.#nudges = new Nudges(gpu.queue, this.#commands);
        this.pixels = new Pixels(gpu, { "commands": this.#commands, "scopes": this.#scopes, "pipelines": this.#pipelines, "target": this.target });
        this.bufferCopies = new BufferCopies((...copy) => this.copy(...copy));
    }

    // False once the resource was removed or the device was lost; then `reason` says which.
    get alive() {
        return this.reason === null;
    }

    get reason() {
        return this.#destroyed ? "it was removed" : this.#lost;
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
        return this.#buffers.allocate(byteLength);
    }

    // The bytes a buffer of this device takes, as allocate() made it (a tensor's, for a cache).
    allocatedBytes(buffer) {
        return this.#buffers.bytesOf(buffer);
    }

    // Frees a buffer. Work recorded before may use it: it is destroyed once that is sent. Work
    // on it afterwards (write(), read(), copy()) throws.
    free(buffer) {
        this.#buffers.free(buffer);
    }

    // Writes host values of a dtype (its typed array) into a buffer, in the type the device
    // stores it in. The write happens on the device's queue, before any work that is submitted
    // later, so work queued but not yet sent is sent first.
    write(buffer, values, dtype) {
        this.#requireAlive();
        this.#buffers.requireLive(buffer);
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
        this.#buffers.requireLive(buffer);
        return this.#reads.start(buffer, dtype, count);
    }

    // Queues a copy of `byteLength` bytes from one buffer, from `sourceOffset` on, to another,
    // from `targetOffset` on; with offsets, all three are multiples of 4.
    copy(source, target, byteLength, sourceOffset = 0, targetOffset = 0) {
        this.#requireAlive();
        this.#buffers.requireLive(source, target);
        this.#commands.endPass();
        this.#scopes.open();
        this.#commands.encoder().copyBufferToBuffer(source, sourceOffset, target, targetOffset, sourceOffset + targetOffset === 0 ? paddedSize(byteLength) : byteLength);
    }

    // The compute pipeline of a WGSL source, compiled in the background, once while the device
    // keeps it by its source: a handle, usable once compiled() has resolved (see pipelines.js).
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
        this.#commands.dispatched();
    }

    /**
     * Sends the queued work. Resolves when the device has checked it and every queued read has
     * its values; rejects with the first error the device reported for the work. Without a read,
     * that is before the GPU has run the work: only a read waits for it.
     */
    async submit() {
        this.#requireAlive();
        this.#scopes.run(() => this.#commands.flush());
        const { reads, mapped } = this.#reads.take();
        const checked = this.#scopes.close();
        if (mapped.length > 0) {
            this.#nudges.during(Promise.allSettled(mapped));
        }
        try {
            await Promise.all([checked, ...mapped]);
        } catch (error) {
            const failure = this.alive ? error : new ResourceLostError(this.#resource, this.reason);
            reads.forEach((read) => read.reject(failure));
            throw failure;
        }
    }

    /**
     * Gives up the work recorded since the last submit, unsent, after a failure in the middle of
     * it (`reason`, which its queued reads reject with): what it reported so far is dropped with
     * it, so that the next work on the device starts clean and gets only its own errors.
     */
    abandon(reason = new Error(`Work on resource "${this.#resource}" was given up before it was sent.`)) {
        this.#commands.discard();
        this.#reads.abandon(reason);
        if (this.alive) {
            this.#scopes.close().catch(() => {});
        }
    }

    destroy() {
        this.#destroyed = true;
        this.#buffers.freeAll();
        this.#reads.clear(new ResourceLostError(this.#resource, "it was removed"));
        this.#nudges.stop();
        this.#pipelines.clear();
        this.pixels.clear();
        this.#commands.discard();
        if (this.#own) {
            this.#gpu.destroy();
        }
    }

    #requireAlive() {
        if (!this.alive) {
            throw new ResourceLostError(this.#resource, this.reason);
        }
    }
}
