// "wasm" kernels of the convolutions: conv2d, conv2dBias, conv2dTranspose and conv2dKernelGradient,
// in WebAssembly SIMD (conv-text.js, kernel-gradient-text.js), for float32 and float64 operands of
// the result's dtype, of one group; other dtypes and more groups run on the "js" kernels
// (backend/js/kernels/conv.js, conv-groups.js). Their results are bit for bit those of the "js"
// kernels and the reference.
//
// Every operand is in the device's memory (core/runtime/executable/host-memory.js), so a kernel
// passes byte addresses. conv2dTranspose copies its kernel into scratch memory with each tap's two
// channel axes swapped, so that its weights are read as conv2d reads its own. Each kernel is a job
// (backend/js/threads/jobs.js), which the device's threads share where it has several, as the
// "js" kernels share theirs: a convolution's result rows, a kernel gradient's taps by blocks of 4
// input channels.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import "../../../ops/definitions/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { defineJob } from "../../js/threads/jobs.js";
import { runJob } from "../../js/threads/run.js";
import { compileModule } from "../assembler/index.js";
import { exportsOf } from "../threads.js";
import { COLUMNS, ROWS, rangesOf } from "./block-text.js";
import { convModuleText } from "./conv-text.js";
import { kernelGradientModuleText } from "./kernel-gradient-text.js";
import { registerWasmKernel, sameDType } from "./register.js";

const ARRAYS = { "float32": Float32Array, "float64": Float64Array };

// The multiply-adds of a node, for the choice between one thread and several.
const WORK = {
    "conv2d": ({ inputs: [, kernel], output }) => sizeOf(output.shape) * sizeOf(kernel.shape.slice(0, 3)),
    "conv2dBias": ({ inputs: [, kernel], output }) => sizeOf(output.shape) * sizeOf(kernel.shape.slice(0, 3)),
    "conv2dTranspose": ({ inputs: [, kernel], output }) => sizeOf(output.shape) * kernel.shape[0] * kernel.shape[1] * kernel.shape[3],
    "conv2dKernelGradient": ({ inputs: [x, gradient], attrs }) => sizeOf(gradient.shape) * attrs.size[0] * attrs.size[1] * x.shape[3]
};

// The positions [start, end) of a result axis of `count` whose input, position * stride + offset,
// is inside [0, size).
function inside(count, stride, offset, size) {
    return [Math.max(0, Math.ceil(-offset / stride)), Math.min(count, Math.floor((size - 1 - offset) / stride) + 1)];
}

/**
 * A convolution job: { key, x, w, out, bias, sizes, rows, pixelRanges, channelRanges, work }: byte
 * addresses, the sizes conv-text.js's functions take after them (H, W, Cin, OH, OW, Cout, kh, kw,
 * top, left, down, across, dh, dw), and the ranges of whole blocks. Its units are the result rows.
 */
defineJob("wasm.convolve", {
    "units": (job) => job.rows,
    "work": (job) => job.work,
    "run": (job, start, end) => {
        const exports = exportsOf(job.key);
        const [H, W, Cin, OH, OW, Cout, kh, kw, top, left, down, across, dh, dw] = job.sizes;
        for (const [R, owStart, owEnd] of job.pixelRanges) {
            for (const [C, oStart, oEnd] of job.channelRanges) {
                exports[`conv${R}x${C}`](job.x, H, W, Cin, job.w, job.out, OH, OW, Cout, kh, kw, top, left, down, across, dh, dw, start, end, owStart, owEnd, oStart, oEnd, job.bias);
            }
        }
    }
});

// conv2d, conv2dBias (`epilogue`) and conv2dTranspose (`transpose`): run(inputs, output, scratch).
function convolution(node, device, epilogue, transpose) {
    const { dtype } = node.output;
    const size = ARRAYS[dtype].BYTES_PER_ELEMENT;
    const key = device.instanceKey(compileModule(convModuleText({ dtype, epilogue, transpose, "shared": device.shared })));
    const [x, kernel] = node.inputs.map((input) => input.shape);
    const [batch, height, width, terms] = x;
    const [kernelHeight, kernelWidth] = kernel;
    const [, outHeight, outWidth, channels] = node.output.shape;
    // conv2d's padding is of its input; conv2dTranspose's of its result, the input of the conv2d
    // it is the gradient of.
    const [top, left] = transpose ? convolutionPadding(outHeight, outWidth, kernel, node.attrs) : convolutionPadding(height, width, kernel, node.attrs);
    const job = {
        key, "x": 0, "w": 0, "out": 0, "bias": 0,
        "sizes": [height, width, terms, outHeight, outWidth, channels, kernelHeight, kernelWidth, top, left, ...node.attrs.strides, ...node.attrs.dilations],
        "rows": batch * outHeight,
        "pixelRanges": rangesOf(outWidth, ROWS),
        "channelRanges": rangesOf(channels, COLUMNS),
        "work": WORK[node.op](node)
    };
    return {
        // conv2dTranspose's kernel, with each tap's channel axes swapped.
        "scratch": transpose ? sizeOf(kernel) * size : 0,
        "run": (inputs, output, scratch) => {
            let weights = inputs[1].data;
            if (transpose) {
                weights = swapChannels(weights, kernel, new ARRAYS[dtype](scratch.buffer, scratch.byteOffset, weights.length));
            }
            job.x = inputs[0].data.byteOffset;
            job.w = weights.byteOffset;
            job.out = output.data.byteOffset;
            job.bias = inputs[2]?.data.byteOffset ?? 0;
            return runJob(device, "wasm.convolve", job, output.data);
        }
    };
}

// The kernel [kh, kw, c, o] as [kh, kw, o, c], into `target`.
function swapChannels(kernel, [kernelHeight, kernelWidth, inner, outer], target) {
    for (let tap = 0; tap < kernelHeight * kernelWidth; tap++) {
        const start = tap * inner * outer;
        for (let c = 0; c < inner; c++) {
            for (let o = 0; o < outer; o++) {
                target[start + o * inner + c] = kernel[start + c * outer + o];
            }
        }
    }
    return target;
}

/**
 * A kernel gradient job: { key, x, g, out, batch, strides, taps, inChannels, columnRanges, work }:
 * byte addresses, the strides kernel-gradient-text.js's functions take, and per tap [where its
 * first position's input and gradient are, its rows and columns of positions whose input is
 * inside, where its part of the result is]. Its units are the taps' blocks of 4 input channels.
 */
defineJob("wasm.kernelGradient", {
    "units": (job) => job.taps.length * Math.ceil(job.inChannels / 4),
    "work": (job) => job.work,
    "run": (job, start, end) => {
        const exports = exportsOf(job.key);
        const blocks = Math.ceil(job.inChannels / 4);
        for (let unit = start; unit < end; unit++) {
            const [xAt, gAt, rows, columns, outAt] = job.taps[Math.floor(unit / blocks)];
            const cStart = (unit % blocks) * 4;
            const cEnd = Math.min(job.inChannels, cStart + 4);
            const R = cEnd - cStart === 4 ? 4 : 1;
            for (const [C, oStart, oEnd] of job.columnRanges) {
                exports[`kgrad${R}x${C}`](job.x + xAt, job.g + gAt, job.out + outAt, job.batch, rows, columns, ...job.strides, cStart, cEnd, oStart, oEnd);
            }
        }
    }
});

// conv2dKernelGradient, for the positions of each tap whose input is inside.
function kernelGradient(node, device) {
    const { dtype } = node.output;
    const size = ARRAYS[dtype].BYTES_PER_ELEMENT;
    const key = device.instanceKey(compileModule(kernelGradientModuleText({ dtype, "shared": device.shared })));
    const [[batch, height, width, inChannels], [, outHeight, outWidth, outChannels]] = node.inputs.map((input) => input.shape);
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const [top, left] = convolutionPadding(height, width, node.attrs.size, node.attrs);
    const [down, across] = node.attrs.strides;
    const [dilationDown, dilationAcross] = node.attrs.dilations;
    const taps = [];
    for (let i = 0; i < kernelHeight; i++) {
        for (let j = 0; j < kernelWidth; j++) {
            // The tap's input of result (oh, ow), offset from (oh * down, ow * across).
            const rowOffset = i * dilationDown - top;
            const columnOffset = j * dilationAcross - left;
            const [ohStart, ohEnd] = inside(outHeight, down, rowOffset, height);
            const [owStart, owEnd] = inside(outWidth, across, columnOffset, width);
            const rows = Math.max(0, ohEnd - ohStart);
            const columns = Math.max(0, owEnd - owStart);
            const xAt = rows > 0 && columns > 0 ? ((ohStart * down + rowOffset) * width + owStart * across + columnOffset) * inChannels * size : 0;
            const gAt = ((ohStart * outWidth + owStart) * outChannels) * size;
            taps.push([xAt, gAt, rows, columns, (i * kernelWidth + j) * inChannels * outChannels * size]);
        }
    }
    const job = {
        key, "x": 0, "g": 0, "out": 0, batch,
        "strides": [across * inChannels * size, down * width * inChannels * size, height * width * inChannels * size, outChannels * size, outWidth * outChannels * size, outHeight * outWidth * outChannels * size],
        taps, inChannels,
        "columnRanges": rangesOf(outChannels, COLUMNS),
        "work": WORK[node.op](node)
    };
    return {
        "run": (inputs, output) => {
            [job.x, job.g] = inputs.map((input) => input.data.byteOffset);
            job.out = output.data.byteOffset;
            return runJob(device, "wasm.kernelGradient", job, output.data);
        }
    };
}

const CREATE = {
    "conv2d": (node, device) => convolution(node, device, null, false),
    "conv2dBias": (node, device) => convolution(node, device, node.attrs.activation === "relu" ? "relu" : "bias", false),
    "conv2dTranspose": (node, device) => convolution(node, device, null, true),
    "conv2dKernelGradient": kernelGradient
};
for (const [op, create] of Object.entries(CREATE)) {
    // Every node of float32 or float64 throughout, of one group.
    registerWasmKernel(op, "simd", { "supports": (node) => sameDType(node) && node.attrs.groups === 1, create });
}
