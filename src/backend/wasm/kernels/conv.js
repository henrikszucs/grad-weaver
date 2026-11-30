// "wasm" kernels of the convolutions: conv2d, conv2dBias, conv2dTranspose and conv2dKernelGradient,
// in WebAssembly SIMD (conv-text.js, kernel-gradient-text.js), for float32 and float64 operands of
// the result's dtype; other dtypes run on the "js" kernels. Their results are bit for bit those of
// the "js" kernels and the reference.
//
// Every operand is in the device's memory (core/runtime/executable/host-memory.js), so a kernel
// passes byte addresses. conv2dTranspose copies its kernel into scratch memory with each tap's two
// channel axes swapped, so that its weights are read as conv2d reads its own.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import "../../../ops/definitions/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { THREAD_WORK } from "../../js/threads/run.js";
import { registerKernel } from "../../kernels.js";
import { compileModule } from "../assembler/index.js";
import { convModuleText } from "./conv-text.js";
import { kernelGradientModuleText } from "./kernel-gradient-text.js";

const DTYPES = ["float32", "float64"];
const ARRAYS = { "float32": Float32Array, "float64": Float64Array };

// The ranges of whole blocks along an axis of `count`: [size, start, end] of the blocks of 4 (or
// 8, 2) and of 1 that cover it.
const ranges = (count, sizes) => {
    const result = [];
    let start = 0;
    for (const size of sizes) {
        const end = size === 1 ? count : start + Math.floor((count - start) / size) * size;
        if (end > start) {
            result.push([size, start, end]);
        }
        start = end;
    }
    return result;
};
const PIXELS = [4, 1];
const CHANNELS = [8, 2, 1];

// The multiply-adds of a node, for the choice between these kernels and the threads of "js".
const WORK = {
    "conv2d": ({ inputs: [x, kernel], output }) => sizeOf(output.shape) * sizeOf(kernel.shape.slice(0, 3)),
    "conv2dBias": ({ inputs: [x, kernel], output }) => sizeOf(output.shape) * sizeOf(kernel.shape.slice(0, 3)),
    "conv2dTranspose": ({ inputs: [x, kernel], output }) => sizeOf(output.shape) * kernel.shape[0] * kernel.shape[1] * kernel.shape[3],
    "conv2dKernelGradient": ({ inputs: [x, gradient], attrs }) => sizeOf(gradient.shape) * attrs.size[0] * attrs.size[1] * x.shape[3]
};

// The positions [start, end) of a result axis of `count` whose input, position * stride + offset,
// is inside [0, size).
function inside(count, stride, offset, size) {
    return [Math.max(0, Math.ceil(-offset / stride)), Math.min(count, Math.floor((size - 1 - offset) / stride) + 1)];
}

// conv2d, conv2dBias (`epilogue`) and conv2dTranspose (`transpose`): run(inputs, output, scratch).
function convolution(node, device, epilogue, transpose) {
    const { dtype } = node.output;
    const size = ARRAYS[dtype].BYTES_PER_ELEMENT;
    const exports = device.instantiate(compileModule(convModuleText({ dtype, epilogue, transpose, "shared": device.shared })));
    const [x, kernel] = node.inputs.map((input) => input.shape);
    const [batch, height, width, terms] = x;
    const [kernelHeight, kernelWidth] = kernel;
    const [, outHeight, outWidth, channels] = node.output.shape;
    // conv2d's padding is of its input; conv2dTranspose's of its result, the input of the conv2d
    // it is the gradient of.
    const [top, left] = transpose ? convolutionPadding(outHeight, outWidth, kernel, node.attrs) : convolutionPadding(height, width, kernel, node.attrs);
    const [down, across] = node.attrs.strides;
    const calls = ranges(outWidth, PIXELS).flatMap(([R, owStart, owEnd]) => ranges(channels, CHANNELS).map(([C, oStart, oEnd]) => [exports[`conv${R}x${C}`], owStart, owEnd, oStart, oEnd]));
    const rows = batch * outHeight;
    return {
        // conv2dTranspose's kernel, with each tap's channel axes swapped.
        "scratch": transpose ? sizeOf(kernel) * size : 0,
        "run": (inputs, output, scratch) => {
            let weights = inputs[1].data;
            if (transpose) {
                weights = swapChannels(weights, kernel, new ARRAYS[dtype](scratch.buffer, scratch.byteOffset, weights.length));
            }
            const xAt = inputs[0].data.byteOffset;
            const biasAt = inputs[2]?.data.byteOffset ?? 0;
            for (const [block, owStart, owEnd, oStart, oEnd] of calls) {
                block(xAt, height, width, terms, weights.byteOffset, output.data.byteOffset, outHeight, outWidth, channels,
                    kernelHeight, kernelWidth, top, left, down, across, 0, rows, owStart, owEnd, oStart, oEnd, biasAt);
            }
            return output.data;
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

// conv2dKernelGradient: a call per tap and block shape, for the positions whose input is inside.
function kernelGradient(node, device) {
    const { dtype } = node.output;
    const size = ARRAYS[dtype].BYTES_PER_ELEMENT;
    const exports = device.instantiate(compileModule(kernelGradientModuleText({ dtype, "shared": device.shared })));
    const [[batch, height, width, inChannels], [, outHeight, outWidth, outChannels]] = node.inputs.map((input) => input.shape);
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const [top, left] = convolutionPadding(height, width, node.attrs.size, node.attrs);
    const [down, across] = node.attrs.strides;
    const strides = [across * inChannels * size, down * width * inChannels * size, height * width * inChannels * size, outChannels * size, outWidth * outChannels * size, outHeight * outWidth * outChannels * size];
    const blocks = ranges(inChannels, PIXELS).flatMap(([R, cStart, cEnd]) => ranges(outChannels, CHANNELS).map(([C, oStart, oEnd]) => [exports[`kgrad${R}x${C}`], cStart, cEnd, oStart, oEnd]));
    // Per tap: where its first position's input and gradient are, how many rows and columns of
    // positions it has, and where its part of the result is (byte offsets).
    const taps = [];
    for (let i = 0; i < kernelHeight; i++) {
        for (let j = 0; j < kernelWidth; j++) {
            const [ohStart, ohEnd] = inside(outHeight, down, i - top, height);
            const [owStart, owEnd] = inside(outWidth, across, j - left, width);
            const rows = Math.max(0, ohEnd - ohStart);
            const columns = Math.max(0, owEnd - owStart);
            const xAt = rows > 0 && columns > 0 ? ((ohStart * down + i - top) * width + owStart * across + j - left) * inChannels * size : 0;
            const gAt = ((ohStart * outWidth + owStart) * outChannels) * size;
            taps.push([xAt, gAt, rows, columns, (i * kernelWidth + j) * inChannels * outChannels * size]);
        }
    }
    return {
        "run": (inputs, output) => {
            const [x, g] = inputs.map((input) => input.data.byteOffset);
            const out = output.data.byteOffset;
            for (const [xAt, gAt, rows, columns, outAt] of taps) {
                for (const [block, cStart, cEnd, oStart, oEnd] of blocks) {
                    block(x + xAt, g + gAt, out + outAt, batch, rows, columns, ...strides, cStart, cEnd, oStart, oEnd);
                }
            }
            return output.data;
        }
    };
}

// True if the kernels take a node: float32 or float64 throughout.
function supports(node) {
    const { dtype } = node.output;
    return DTYPES.includes(dtype) && node.inputs.every((input) => input.dtype === dtype);
}

// Cheaper than the "js" kernels (0.25), except where those share a large convolution with the
// device's threads, which these kernels do not do yet.
const costOf = (op) => (node, device) => (device.threads > 1 && WORK[op](node) >= THREAD_WORK ? 0.3 : 0.1);

const CREATE = {
    "conv2d": (node, device) => convolution(node, device, null, false),
    "conv2dBias": (node, device) => convolution(node, device, node.attrs.activation === "relu" ? "relu" : "bias", false),
    "conv2dTranspose": (node, device) => convolution(node, device, null, true),
    "conv2dKernelGradient": kernelGradient
};
for (const [op, create] of Object.entries(CREATE)) {
    registerKernel({ op, "backend": "wasm", "name": `wasm.${op}.simd`, "dtypes": DTYPES, supports, "cost": costOf(op), create });
}
