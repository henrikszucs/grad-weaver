// The "webgpu" backend: runs on a GPU through WebGPU. Browsers and Deno have WebGPU built in
// (navigator.gpu); Node uses the "webgpu" package (Dawn) if it is installed.
// See "Backend interface" in docs/plans/core-architecture.md, and Phases 1 and 2 of
// docs/plans/desktop-gpu-acceleration.md.
//
// The device calculates in float32, int32, uint32 and bool. Narrower dtypes are widened: held
// in a wider type and rounded back after each op. What no GPU type holds (float64) runs on
// the host. See dtypes.js, and core/compiler/placement.js for what runs where.
//
// Kernels only queue work: their run() records a dispatch into the device's command encoder.
// submit() sends everything queued, and read() fetches a buffer's values once it was sent.

// The ops must exist before kernels can be registered for them, and the host work of a step
// on this device runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { getDType } from "../../core/dtype.js";
import { trackBytes, untrackBytes } from "../../core/memory.js";
import { notImplemented, OutOfMemoryError, ResourceLostError } from "../../errors.js";
import { registerGenerator, registerKernel } from "../kernels.js";
import { computeDTypeOf, layoutOf, NATIVE, storageDTypeOf, supports } from "./dtypes.js";
import { normalizeAxis } from "../../core/graph/shape.js";
import {
    broadcastShader, concatPartShader, conv2dKernelGradientShader, conv2dShader, conv2dTransposeShader, gatherRowsShader, matmulShader, normalizeGradShader,
    normalizeShader, randomUniformShader, reduceShader, reduceSplitShader, scatterAddShader, sliceShader, softmaxShader, splitPays, transposeShader, varianceShader
} from "./shaders.js";
import { canEmit, elementwiseShader } from "./wgsl.js";

// Optional WebGPU features the backend uses when the adapter has them. "shader-f16" lets the
// device store float16, fp8 and fp4 in 16 bits instead of 32.
const OPTIONAL_FEATURES = ["shader-f16"];

// Flags from the WebGPU specification. Taken from there rather than from the GPUBufferUsage
// and GPUMapMode globals, which Node's "webgpu" package does not install.
const USAGE_MAP_READ = 0x0001;
const USAGE_COPY_SRC = 0x0004;
const USAGE_COPY_DST = 0x0008;
const USAGE_STORAGE = 0x0080;
const MAP_MODE_READ = 0x0001;

// Buffer sizes are multiples of 4 bytes, and never 0: a binding cannot be empty.
const paddedSize = (byteLength) => Math.max(4, Math.ceil(byteLength / 4) * 4);

// The WebGPU entry point of this runtime, or null. Looked up once.
let pendingGPU = null;
function findGPU() {
    pendingGPU ??= (async () => {
        if (globalThis.navigator?.gpu) {
            return globalThis.navigator.gpu;
        }
        if (typeof process === "object" && typeof process.versions?.node === "string") {
            try {
                // The name is put together when this runs, so that neither the minifier nor a
                // bundler sees a fixed module name: a browser bundle must not try to include
                // the package, and browsers never get here.
                const name = ["web", "gpu"].join("");
                const { create } = await import(/* webpackIgnore: true */ /* @vite-ignore */ name);
                return create([]);
            } catch {
                return null;
            }
        }
        return null;
    })();
    return pendingGPU;
}

class WebGpuDevice {
    // Buffers are GPU memory, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    // The dtypes the device calculates in; others are widened to them (see dtypes.js).
    dtypes = NATIVE;
    features;
    // What shaders are built for: { f16, maxWorkgroups }.
    target;
    #resource;
    #gpu;
    // buffer -> its size, for gw.memory()
    #buffers = new Map();
    #destroyed = false;
    #lost = null;
    #encoder = null;
    #pass = null;
    // Reads queued since the last submit: { staging, dtype, count, resolve, reject }.
    #reads = [];
    // True while error scopes are open; submit() closes them.
    #scoped = false;
    // Errors the device reported outside an error scope.
    #uncaptured = [];
    // Compiled pipelines by their source.
    #pipelines = new Map();

    constructor(resource, gpu, features) {
        this.#resource = resource;
        this.#gpu = gpu;
        this.features = new Set(features);
        this.target = Object.freeze({
            "f16": this.features.has("shader-f16") && typeof Float16Array === "function",
            "maxWorkgroups": gpu.limits.maxComputeWorkgroupsPerDimension
        });
        gpu.lost.then((info) => {
            if (!this.#destroyed) {
                this.#lost = info?.message || "the GPU device was lost";
            }
        });
        const record = (event) => this.#uncaptured.push(event.error);
        if (typeof gpu.addEventListener === "function") {
            gpu.addEventListener("uncapturederror", record);
        } else {
            gpu.onuncapturederror = record;
        }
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
        this.#open();
        const buffer = this.#gpu.createBuffer({ size, "usage": USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST });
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
        const { array } = layoutOf(dtype, this.target);
        let data = values.constructor === array ? values : new array(values);
        data = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        if (data.byteLength % 4 !== 0) {
            // Writes are whole 4-byte words: an odd number of 16-bit values gets a zero after it.
            const padded = new Uint8Array(paddedSize(data.byteLength));
            padded.set(data);
            data = padded;
        }
        this.#flush();
        this.#open();
        this.#gpu.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
    }

    // Queues a read of `count` elements of a dtype. Resolves to them, in the dtype's typed
    // array, after the next submit().
    read(buffer, dtype, count) {
        this.#requireAlive();
        const size = paddedSize(count * layoutOf(dtype, this.target).bytes);
        const staging = this.#gpu.createBuffer({ size, "usage": USAGE_MAP_READ | USAGE_COPY_DST });
        this.#endPass();
        this.#open();
        this.#encoderNow().copyBufferToBuffer(buffer, 0, staging, 0, size);
        return new Promise((resolve, reject) => this.#reads.push({ staging, dtype, count, resolve, reject }));
    }

    // Queues a copy of `byteLength` bytes from one buffer to another.
    copy(source, target, byteLength) {
        this.#requireAlive();
        this.#endPass();
        this.#open();
        this.#encoderNow().copyBufferToBuffer(source, 0, target, 0, paddedSize(byteLength));
    }

    // The compute pipeline of a WGSL source, compiled once per device.
    pipeline(source) {
        let pipeline = this.#pipelines.get(source);
        if (!pipeline) {
            this.#requireAlive();
            this.#open();
            const module = this.#gpu.createShaderModule({ "code": source });
            pipeline = this.#gpu.createComputePipeline({ "layout": "auto", "compute": { module, "entryPoint": "main" } });
            this.#pipelines.set(source, pipeline);
        }
        return pipeline;
    }

    bindGroup(pipeline, buffers) {
        return this.#gpu.createBindGroup({
            "layout": pipeline.getBindGroupLayout(0),
            "entries": buffers.map((buffer, binding) => ({ binding, "resource": { buffer } }))
        });
    }

    // Queues a run of a pipeline over a grid of workgroups.
    dispatch(pipeline, bindGroup, [x, y, z]) {
        this.#requireAlive();
        this.#open();
        if (!this.#pass) {
            this.#pass = this.#encoderNow().beginComputePass();
        }
        this.#pass.setPipeline(pipeline);
        this.#pass.setBindGroup(0, bindGroup);
        this.#pass.dispatchWorkgroups(x, y, z);
    }

    /**
     * Sends the queued work. Resolves when the device has run it and every queued read has
     * its values; rejects with the first error the device reported for the work.
     */
    async submit() {
        this.#requireAlive();
        this.#flush();
        const reads = this.#reads;
        this.#reads = [];
        const checked = this.#close();
        const mapped = reads.map((read) => read.staging.mapAsync(MAP_MODE_READ).then(() => {
            const layout = layoutOf(read.dtype, this.target);
            const stored = new layout.array(read.staging.getMappedRange().slice(0, read.count * layout.bytes));
            read.staging.unmap();
            read.staging.destroy();
            // Into the dtype's own typed array: a bool comes back as a u32 of 0 or 1, an int8 as
            // an i32, an fp8 as an f16. The values fit exactly.
            const { array } = getDType(read.dtype);
            read.resolve(stored.constructor === array ? stored : new array(stored));
        }));
        try {
            await Promise.all([checked, ...mapped]);
        } catch (error) {
            const failure = this.alive ? error : new ResourceLostError(this.#resource, this.#lost ?? "it was removed");
            reads.forEach((read) => read.reject(failure));
            throw failure;
        }
    }

    destroy() {
        this.#destroyed = true;
        for (const buffer of [...this.#buffers.keys()]) {
            this.free(buffer);
        }
        this.#reads.forEach((read) => read.reject(new ResourceLostError(this.#resource, "it was removed")));
        this.#reads = [];
        this.#pipelines.clear();
        this.#encoder = null;
        this.#pass = null;
        this.#gpu.destroy();
    }

    #requireAlive() {
        if (this.#destroyed) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
        if (this.#lost !== null) {
            throw new ResourceLostError(this.#resource, this.#lost);
        }
    }

    #encoderNow() {
        this.#encoder ??= this.#gpu.createCommandEncoder();
        return this.#encoder;
    }

    #endPass() {
        if (this.#pass) {
            this.#pass.end();
            this.#pass = null;
        }
    }

    #flush() {
        this.#endPass();
        if (this.#encoder) {
            this.#gpu.queue.submit([this.#encoder.finish()]);
            this.#encoder = null;
        }
    }

    // Everything the device does between two submits is checked for errors: out of memory,
    // and invalid work (which would be a bug in a kernel).
    #open() {
        if (!this.#scoped) {
            this.#gpu.pushErrorScope("out-of-memory");
            this.#gpu.pushErrorScope("validation");
            this.#scoped = true;
        }
    }

    async #close() {
        let found = this.#uncaptured.shift() ?? null;
        if (this.#scoped) {
            this.#scoped = false;
            const validation = this.#gpu.popErrorScope();
            const memory = this.#gpu.popErrorScope();
            const [invalid, exhausted] = await Promise.all([validation, memory]);
            found = exhausted ?? invalid ?? found;
        }
        if (found) {
            if (found.constructor?.name === "GPUOutOfMemoryError") {
                throw new OutOfMemoryError(this.#resource, 0, { "cause": found });
            }
            throw new Error(`WebGPU reported an error on resource "${this.#resource}": ${found.message}`, { "cause": found });
        }
    }
}

export default {
    "name": "webgpu",
    "interfaceVersion": 1,
    async isAvailable() {
        const gpu = await findGPU();
        if (!gpu) {
            return false;
        }
        try {
            return (await gpu.requestAdapter()) !== null;
        } catch {
            return false;
        }
    },
    /**
     * - device:  choosing a GPU is not implemented yet
     * - options: { features }: the optional WebGPU features to use, of those the backend knows
     *            ("shader-f16"). Default: each one the adapter has.
     */
    async createDevice({ resource, device, options = {} }) {
        if (device !== undefined) {
            throw notImplemented("Choosing a GPU with the \"device\" option of the \"webgpu\" backend");
        }
        const wanted = options?.features ?? OPTIONAL_FEATURES;
        if (!Array.isArray(wanted) || wanted.some((feature) => !OPTIONAL_FEATURES.includes(feature))) {
            throw new TypeError(`The "features" option of the "webgpu" backend must be an array of: ${OPTIONAL_FEATURES.join(", ")}.`);
        }
        const gpu = await findGPU();
        const adapter = await gpu?.requestAdapter({ "powerPreference": "high-performance" });
        if (!adapter) {
            throw new Error("WebGPU has no GPU to offer in this runtime.");
        }
        const features = wanted.filter((feature) => adapter.features.has(feature));
        // The adapter's own limits, not the defaults: fused kernels bind many buffers, and
        // tensors can be larger than the default binding size.
        const { limits } = adapter;
        const gpuDevice = await adapter.requestDevice({
            "requiredFeatures": features,
            "requiredLimits": {
                "maxBufferSize": limits.maxBufferSize,
                "maxStorageBufferBindingSize": limits.maxStorageBufferBindingSize,
                "maxStorageBuffersPerShaderStage": limits.maxStorageBuffersPerShaderStage
            }
        });
        return new WebGpuDevice(resource, gpuDevice, features);
    }
};

// --- Kernels ----------------------------------------------------------------------------------

/**
 * A kernel of `op` that runs one compute shader. `shader(node, target)` returns { source,
 * workgroups, count }; the bind group is made again only when the buffers change (a variable's
 * buffer differs from one pass of a dataset to the next). It handles every dtype whose result
 * the GPU calculates exactly (see supports() in dtypes.js).
 */
function shaderKernel(op, shader) {
    return {
        op,
        "backend": "webgpu",
        "dtypes": (dtype) => supports(op, dtype),
        "create": (node, device) => {
            const { source, workgroups, count } = shader(node, device.target);
            const pipeline = device.pipeline(source);
            let bound = [];
            let group = null;
            return {
                "run": (inputs, output) => {
                    if (count === 0) {
                        return;
                    }
                    const buffers = [...inputs.map((input) => input.data), output.data];
                    if (group === null || buffers.some((buffer, index) => buffer !== bound[index])) {
                        group = device.bindGroup(pipeline, buffers);
                        bound = buffers;
                    }
                    device.dispatch(pipeline, group, workgroups);
                },
                source
            };
        }
    };
}

/**
 * A kernel of `op` that runs several shaders in turn. `build(node, target)` returns
 * { passes: [{ source, workgroups, count }], scratch }: every pass binds the node's inputs, the
 * kernel's scratch memory (`scratch` bytes, which the plan allocates), then the result.
 * - dtypes: the dtypes it handles (default: float32 only)
 * - cost:   its cost estimate for a node, for kernel selection
 */
function passesKernel(op, build, { dtypes = ["float32"], cost } = {}) {
    return {
        op,
        "backend": "webgpu",
        dtypes,
        ...(cost ? { cost } : {}),
        "create": (node, device) => {
            const { passes, scratch } = build(node, device.target);
            const prepared = passes.map((pass) => ({ ...pass, "pipeline": device.pipeline(pass.source), "group": null, "bound": [] }));
            return {
                "run": (inputs, output, own) => {
                    const buffers = [...inputs.map((input) => input.data), own, output.data];
                    for (const pass of prepared) {
                        if (pass.count === 0) {
                            continue;
                        }
                        if (pass.group === null || buffers.some((buffer, position) => buffer !== pass.bound[position])) {
                            pass.group = device.bindGroup(pass.pipeline, buffers);
                            pass.bound = buffers;
                        }
                        device.dispatch(pass.pipeline, pass.group, pass.workgroups);
                    }
                },
                "source": prepared.map((pass) => pass.source).join("\n\n"),
                scratch
            };
        }
    };
}

// The kernel generator: one shader for each fused group of element-wise instructions.
function emitElementwise(group, values, shapes, device) {
    const { source, workgroups, count } = elementwiseShader(group, values, shapes, device.target);
    const pipeline = device.pipeline(source);
    let bound = [];
    let bindGroup = null;
    return {
        "run": (inputs, outputs) => {
            if (count === 0) {
                return;
            }
            const buffers = [...inputs, ...outputs];
            if (bindGroup === null || buffers.some((buffer, index) => buffer !== bound[index])) {
                bindGroup = device.bindGroup(pipeline, buffers);
                bound = buffers;
            }
            device.dispatch(pipeline, bindGroup, workgroups);
        },
        source
    };
}

registerGenerator("webgpu", {
    // WGSL is compiled by the device, so no content security policy stands in the way.
    "canGenerate": () => true,
    canEmit,
    "emit": emitElementwise,
    "computeDType": computeDTypeOf
});

// Every element-wise op the emitter knows also has a kernel of its own: a group of one.
for (const op of ["add", "sub", "mul", "div", "greater", "neg", "abs", "relu", "sqrt", "exp", "log", "select", "cast", "sigmoid", "quantize"]) {
    registerKernel({
        "name": `webgpu.${op}.generated`,
        ...shaderKernel(op, (node, target) => {
            // The node as a program of one instruction, so that the emitter can read it.
            const values = [...node.inputs, node.output];
            const group = { "members": [{ op, "inputs": node.inputs.map((_, index) => index), "output": node.inputs.length, "attrs": node.attrs }], "inputs": node.inputs.map((_, index) => index), "outputs": [node.inputs.length] };
            return elementwiseShader(group, values, values.map((value) => value.shape), target);
        })
    });
}

registerKernel({ "name": "webgpu.matmul.tiled", ...shaderKernel("matmul", matmulShader) });
registerKernel({ "name": "webgpu.reduceSum.generated", ...shaderKernel("reduceSum", reduceShader) });
registerKernel({ "name": "webgpu.reduceMean.generated", ...shaderKernel("reduceMean", reduceShader) });
registerKernel({ "name": "webgpu.reduceMax.generated", ...shaderKernel("reduceMax", reduceShader) });
registerKernel({ "name": "webgpu.conv2d.direct", ...shaderKernel("conv2d", conv2dShader) });
registerKernel({ "name": "webgpu.conv2dTranspose.direct", ...shaderKernel("conv2dTranspose", conv2dTransposeShader) });
registerKernel({ "name": "webgpu.conv2dKernelGradient.direct", ...shaderKernel("conv2dKernelGradient", conv2dKernelGradientShader) });
registerKernel({ "name": "webgpu.transpose.generated", ...shaderKernel("transpose", transposeShader) });
registerKernel({ "name": "webgpu.broadcastTo.generated", ...shaderKernel("broadcastTo", broadcastShader) });
registerKernel({ "name": "webgpu.gather.rows", ...shaderKernel("gather", gatherRowsShader) });
registerKernel({ "name": "webgpu.scatterAdd.direct", ...shaderKernel("scatterAdd", scatterAddShader) });
registerKernel({ "name": "webgpu.slice.copy", ...shaderKernel("slice", sliceShader) });
registerKernel({ "name": "webgpu.randomUniform.philox", ...shaderKernel("randomUniform", randomUniformShader) });

// A dispatch per input, each copying the input into its place in the result.
registerKernel({
    "op": "concat",
    "backend": "webgpu",
    "name": "webgpu.concat.copy",
    "dtypes": (dtype) => supports("concat", dtype),
    "create": (node, device) => {
        const along = normalizeAxis(node.attrs.axis, node.output.shape.length);
        let offset = 0;
        const parts = node.inputs.map((input) => {
            const part = concatPartShader(input, node.output, along, offset, device.target);
            offset += input.shape[along];
            return { ...part, "pipeline": device.pipeline(part.source), "bound": [], "group": null };
        });
        return {
            "run": (inputs, output) => {
                parts.forEach((part, index) => {
                    if (part.count === 0) {
                        return;
                    }
                    const buffers = [inputs[index].data, output.data];
                    if (part.group === null || buffers.some((buffer, position) => buffer !== part.bound[position])) {
                        part.group = device.bindGroup(part.pipeline, buffers);
                        part.bound = buffers;
                    }
                    device.dispatch(part.pipeline, part.group, part.workgroups);
                });
            },
            "source": parts.map((part) => part.source).join("\n\n")
        };
    }
});

// Composite ops: float32 only. Other dtypes are lowered to their decompositions.
registerKernel({ "name": "webgpu.softmax.rows", ...shaderKernel("softmax", softmaxShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.logSoftmax.rows", ...shaderKernel("logSoftmax", softmaxShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.variance.groups", ...passesKernel("variance", varianceShader) });
registerKernel({ "name": "webgpu.normalize.groups", ...passesKernel("normalize", normalizeShader) });
registerKernel({ "name": "webgpu.normalizeGrad.groups", ...passesKernel("normalizeGrad", normalizeGradShader) });

// Reductions with few results of long sums: split into chunks (see reduceSplitShader). Chosen over
// the generated reductions by cost where that pays.
for (const op of ["reduceSum", "reduceMean", "reduceMax"]) {
    registerKernel({
        "name": `webgpu.${op}.split`,
        ...passesKernel(op, reduceSplitShader, { "dtypes": (dtype) => supports(op, dtype), "cost": (node) => (splitPays(node) ? 0.5 : 2) })
    });
}

// A Dense or Conv2D layer as one op (ops/rewrites.js): the product with the bias and the
// activation applied as each result is stored. float32 only; elsewhere no rewrite happens.
registerKernel({ "name": "webgpu.dense.tiled", ...shaderKernel("dense", matmulShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.conv2dBias.direct", ...shaderKernel("conv2dBias", conv2dShader), "dtypes": ["float32"] });

// The product of two quantized matrices: the tiled matmul on int32 sums of the codes, rescaled.
registerKernel({ "name": "webgpu.quantizedMatmul.tiled", ...shaderKernel("quantizedMatmul", matmulShader), "dtypes": ["float32"] });
