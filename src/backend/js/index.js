// The "js" backend: runs on the CPU in plain JavaScript. It is the default backend, and its
// reference kernels are what every other backend is tested against.
// See "Backend interface" in docs/plans/core-architecture.md.

import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../errors.js";
import { convolved } from "../../ops/definitions/conv.js";
import { getOp, listOps } from "../../ops/registry.js";
import { getReferenceKernel, hasReferenceKernel } from "../../ops/reference/index.js";
import { wrapsAt32Bits } from "../../ops/reference/util.js";
import { registerGenerator, registerKernel } from "../kernels.js";
import { canEmit, canGenerate, emitElementwise } from "./emit.js";
import "./composite.js";

// A "js" device is this process's memory. Buffers are ArrayBuffers.
class JsDevice {
    // Kernels read and write host memory directly (see core/runtime/executable.js).
    hostMemory = true;
    features = new Set();
    #resource;
    #buffers = new Set();
    #destroyed = false;

    constructor(resource) {
        this.#resource = resource;
    }

    // False once the resource was removed.
    get alive() {
        return !this.#destroyed;
    }

    allocate(byteLength) {
        if (this.#destroyed) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
        let buffer;
        try {
            buffer = new ArrayBuffer(byteLength);
        } catch (error) {
            // The engine reports memory it cannot provide as a RangeError.
            throw new OutOfMemoryError(this.#resource, byteLength, { "cause": error });
        }
        this.#buffers.add(buffer);
        trackBytes(this.#resource, byteLength);
        return buffer;
    }

    free(buffer) {
        if (this.#buffers.delete(buffer)) {
            untrackBytes(this.#resource, buffer.byteLength);
        }
    }

    // Kernels run at once on this backend, so there is nothing to send.
    async submit() {}

    destroy() {
        this.#destroyed = true;
        for (const buffer of [...this.#buffers]) {
            this.free(buffer);
        }
    }
}

export default {
    "name": "js",
    "interfaceVersion": 1,
    async isAvailable() {
        return true;
    },
    async createDevice({ resource }) {
        return new JsDevice(resource);
    }
};

// --- Kernels ----------------------------------------------------------------------------------

// Fused element-wise groups become generated JavaScript (see emit.js).
registerGenerator("js", { canGenerate, canEmit, "emit": emitElementwise });

// Every reference kernel is a general "js" kernel for its op.
for (const op of listOps()) {
    if (hasReferenceKernel(op.name) && !getOp(op.name).passthrough) {
        const reference = getReferenceKernel(op.name);
        registerKernel({
            "op": op.name,
            "backend": "js",
            "name": `js.${op.name}.reference`,
            "create": (node) => ({ "run": (inputs, output) => reference(inputs, node.attrs, output) })
        });
    }
}

/**
 * Matrix product, one result row at a time. For each row of `a`, the rows of `b` are scaled and
 * added up into a row of doubles, which is then stored. Memory is walked in order, which makes
 * this several times faster than the reference kernel. The additions happen in the same order
 * and precision as in the reference, so the result is bit-for-bit the same.
 */
registerKernel({
    "op": "matmul",
    "backend": "js",
    "name": "js.matmul.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        let sums = new Float64Array(0);
        return {
            "run": ([a, b], output) => {
                const [rows, inner] = a.shape;
                const columns = b.shape[1];
                if (sums.length !== columns) {
                    sums = new Float64Array(columns);
                }
                const left = a.data;
                const right = b.data;
                const result = output.data;
                for (let i = 0; i < rows; i++) {
                    sums.fill(0);
                    for (let k = 0; k < inner; k++) {
                        const scale = left[i * inner + k];
                        const offset = k * columns;
                        if (wrapped) {
                            for (let j = 0; j < columns; j++) {
                                sums[j] = (sums[j] + Math.imul(scale, right[offset + j])) | 0;
                            }
                        } else {
                            for (let j = 0; j < columns; j++) {
                                sums[j] += scale * right[offset + j];
                            }
                        }
                    }
                    result.set(sums, i * columns);
                }
                return result;
            }
        };
    }
});

// --- Convolution, a row of channels at a time -------------------------------------------------

// The three convolution ops, each summing a row of channels at once in a row of doubles that is
// then stored, with memory walked in order. Each result element still gets its additions in the
// order and precision of the reference kernel, so the results are bit-for-bit the same.

function convolutionPadding(height, width, [kernelHeight, kernelWidth], { strides, padding }) {
    return [convolved(height, kernelHeight, strides[0], padding).before, convolved(width, kernelWidth, strides[1], padding).before];
}

// Adds scale times values[offset, offset + sums.length) into sums.
function addScaled(sums, scale, values, offset, wrapped) {
    if (wrapped) {
        for (let k = 0; k < sums.length; k++) {
            sums[k] = (sums[k] + Math.imul(scale, values[offset + k])) | 0;
        }
    } else {
        for (let k = 0; k < sums.length; k++) {
            sums[k] += scale * values[offset + k];
        }
    }
}

// conv2d: for each result pixel, the output channels; adds in the order kernel row, kernel
// column, input channel. `store(sums, offset)` stores the channels of a pixel.
function convolveRows(x, kernel, output, attrs, wrapped, store) {
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const sums = new Float64Array(outChannels);
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                sums.fill(0);
                for (let i = 0; i < kernelHeight; i++) {
                    const ih = oh * down + i - top;
                    if (ih < 0 || ih >= height) {
                        continue;
                    }
                    for (let j = 0; j < kernelWidth; j++) {
                        const iw = ow * across + j - left;
                        if (iw < 0 || iw >= width) {
                            continue;
                        }
                        const xOffset = ((b * height + ih) * width + iw) * inChannels;
                        const kernelOffset = (i * kernelWidth + j) * inChannels * outChannels;
                        for (let c = 0; c < inChannels; c++) {
                            addScaled(sums, x.data[xOffset + c], kernel.data, kernelOffset + c * outChannels, wrapped);
                        }
                    }
                }
                store(sums, ((b * outHeight + oh) * outWidth + ow) * outChannels);
            }
        }
    }
    return output.data;
}

registerKernel({
    "op": "conv2d",
    "backend": "js",
    "name": "js.conv2d.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        return { "run": ([x, kernel], output) => convolveRows(x, kernel, output, node.attrs, wrapped, (sums, offset) => output.data.set(sums, offset)) };
    }
});

// conv2dBias, a composite op: conv2d as js.conv2d.rows computes it, rounded as conv2d stores it,
// then the bias added and rounded as add stores it, then relu; bit for bit its decomposition.
registerKernel({
    "op": "conv2dBias",
    "backend": "js",
    "name": "js.conv2dBias.rows",
    "dtypes": ["float32", "float64"],
    "cost": () => 0.25,
    "create": (node) => {
        const round = node.output.dtype === "float32" ? Math.fround : (value) => value;
        const relu = node.attrs.activation === "relu";
        return {
            "run": ([x, kernel, bias], output) => convolveRows(x, kernel, output, node.attrs, false, (sums, offset) => {
                for (let c = 0; c < sums.length; c++) {
                    const value = round(round(sums[c]) + bias.data[c]);
                    output.data[offset + c] = relu && value < 0 ? 0 : value;
                }
            })
        };
    }
});

// conv2dTranspose: for each result pixel, the input channels; adds in the order kernel row,
// kernel column, output channel.
registerKernel({
    "op": "conv2dTranspose",
    "backend": "js",
    "name": "js.conv2dTranspose.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        return {
            "run": ([x, kernel], output) => {
                const [batch, inHeight, inWidth, outChannels] = x.shape;
                const [kernelHeight, kernelWidth, channels] = kernel.shape;
                const [, height, width] = output.shape;
                const [top, left] = convolutionPadding(height, width, kernel.shape, node.attrs);
                const [down, across] = node.attrs.strides;
                const sums = new Float64Array(channels);
                const result = output.data;
                for (let b = 0; b < batch; b++) {
                    for (let h = 0; h < height; h++) {
                        for (let w = 0; w < width; w++) {
                            sums.fill(0);
                            for (let i = 0; i < kernelHeight; i++) {
                                const shiftedH = h + top - i;
                                const oh = shiftedH / down;
                                if (shiftedH < 0 || !Number.isInteger(oh) || oh >= inHeight) {
                                    continue;
                                }
                                for (let j = 0; j < kernelWidth; j++) {
                                    const shiftedW = w + left - j;
                                    const ow = shiftedW / across;
                                    if (shiftedW < 0 || !Number.isInteger(ow) || ow >= inWidth) {
                                        continue;
                                    }
                                    const xOffset = ((b * inHeight + oh) * inWidth + ow) * outChannels;
                                    const kernelOffset = (i * kernelWidth + j) * channels * outChannels;
                                    for (let o = 0; o < outChannels; o++) {
                                        const scale = x.data[xOffset + o];
                                        for (let c = 0; c < channels; c++) {
                                            const k = kernel.data[kernelOffset + c * outChannels + o];
                                            sums[c] = wrapped ? (sums[c] + Math.imul(scale, k)) | 0 : sums[c] + scale * k;
                                        }
                                    }
                                }
                            }
                            result.set(sums, ((b * height + h) * width + w) * channels);
                        }
                    }
                }
                return result;
            }
        };
    }
});

// conv2dKernelGradient: for each kernel position and input channel, the output channels; adds
// in the order batch, result row, result column.
registerKernel({
    "op": "conv2dKernelGradient",
    "backend": "js",
    "name": "js.conv2dKernelGradient.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        return {
            "run": ([x, gradient], output) => {
                const [batch, height, width, inChannels] = x.shape;
                const [, outHeight, outWidth, outChannels] = gradient.shape;
                const [kernelHeight, kernelWidth] = node.attrs.size;
                const [top, left] = convolutionPadding(height, width, node.attrs.size, node.attrs);
                const [down, across] = node.attrs.strides;
                const sums = new Float64Array(outChannels);
                const result = output.data;
                for (let i = 0; i < kernelHeight; i++) {
                    for (let j = 0; j < kernelWidth; j++) {
                        for (let c = 0; c < inChannels; c++) {
                            sums.fill(0);
                            for (let b = 0; b < batch; b++) {
                                for (let oh = 0; oh < outHeight; oh++) {
                                    const ih = oh * down + i - top;
                                    if (ih < 0 || ih >= height) {
                                        continue;
                                    }
                                    for (let ow = 0; ow < outWidth; ow++) {
                                        const iw = ow * across + j - left;
                                        if (iw < 0 || iw >= width) {
                                            continue;
                                        }
                                        const scale = x.data[((b * height + ih) * width + iw) * inChannels + c];
                                        addScaled(sums, scale, gradient.data, ((b * outHeight + oh) * outWidth + ow) * outChannels, wrapped);
                                    }
                                }
                            }
                            result.set(sums, ((i * kernelWidth + j) * inChannels + c) * outChannels);
                        }
                    }
                }
                return result;
            }
        };
    }
});
