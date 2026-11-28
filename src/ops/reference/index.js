// JavaScript reference kernels: the "js" backend's implementation of every primitive op, and
// the reference that other backends are tested against. Written for clarity, not speed.
//
// A kernel is `(inputs, attrs, output) => values`:
// - inputs: [{ data, shape, dtype }] with real (not symbolic) shapes
// - attrs:  the node's attributes
// - output: { shape, dtype } of the result, and optionally `data`: a typed array of the
//           right type and length to write the result into (its old contents are garbage)
// - values: a typed array in the host representation of output.dtype. A kernel that was given
//           output.data usually returns it, but may return another array (the caller copies).
// Kernels never change their inputs.

import "../definitions/index.js";
import { castValues, getDType, promote } from "../../core/dtype.js";
import { normalizeAxes, normalizeAxis, sizeOf } from "../../core/graph/shape.js";
import { hashString, philox } from "../../core/random.js";
import { convolved } from "../definitions/conv.js";
import { transposeAxes } from "../definitions/shape.js";
import { broadcastMap, offsetMap, stridesOf, wrapsAt32Bits } from "./util.js";

const kernels = new Map();

export function defineReferenceKernel(op, run) {
    if (kernels.has(op)) {
        throw new Error(`Op "${op}" already has a reference kernel.`);
    }
    kernels.set(op, run);
}

export function hasReferenceKernel(op) {
    return kernels.has(op);
}

export function getReferenceKernel(op) {
    const kernel = kernels.get(op);
    if (!kernel) {
        throw new Error(`Op "${op}" has no reference kernel.`);
    }
    return kernel;
}

function allocate(output) {
    return output.data ?? new (getDType(output.dtype).array)(sizeOf(output.shape));
}

// --- Element-wise -----------------------------------------------------------------------------

function unary(compute) {
    return ([x], attrs, output) => {
        const result = allocate(output);
        for (let i = 0; i < result.length; i++) {
            result[i] = compute(x.data[i]);
        }
        return result;
    };
}

function binary(compute) {
    return ([a, b], attrs, output) => {
        const result = allocate(output);
        const mapA = broadcastMap(a.shape, output.shape);
        const mapB = broadcastMap(b.shape, output.shape);
        for (let i = 0; i < result.length; i++) {
            result[i] = compute(a.data[mapA ? mapA[i] : i], b.data[mapB ? mapB[i] : i]);
        }
        return result;
    };
}

defineReferenceKernel("add", binary((a, b) => a + b));
defineReferenceKernel("sub", binary((a, b) => a - b));
// A product of two 32-bit integers can pass 2^53, where a double drops its low bits.
const multiply = binary((a, b) => a * b);
const multiplyWrapped = binary((a, b) => Math.imul(a, b));
defineReferenceKernel("mul", (inputs, attrs, output) => (wrapsAt32Bits(output.dtype) ? multiplyWrapped : multiply)(inputs, attrs, output));
defineReferenceKernel("div", binary((a, b) => a / b));
defineReferenceKernel("greater", binary((a, b) => (a > b ? 1 : 0)));

defineReferenceKernel("neg", unary((x) => -x));
defineReferenceKernel("abs", unary(Math.abs));
defineReferenceKernel("sqrt", unary(Math.sqrt));
defineReferenceKernel("exp", unary(Math.exp));
defineReferenceKernel("log", unary(Math.log));
// Written so that NaN stays NaN.
defineReferenceKernel("relu", unary((x) => (x < 0 ? 0 : x)));

defineReferenceKernel("cast", ([x], attrs, output) => castValues(x.data, output.dtype));

defineReferenceKernel("select", ([condition, a, b], attrs, output) => {
    const result = allocate(output);
    const mapC = broadcastMap(condition.shape, output.shape);
    const mapA = broadcastMap(a.shape, output.shape);
    const mapB = broadcastMap(b.shape, output.shape);
    for (let i = 0; i < result.length; i++) {
        result[i] = condition.data[mapC ? mapC[i] : i] ? a.data[mapA ? mapA[i] : i] : b.data[mapB ? mapB[i] : i];
    }
    return result;
});

// --- Shape ------------------------------------------------------------------------------------

// The elements and their order stay the same, so the data is shared, not copied.
defineReferenceKernel("reshape", ([x]) => x.data);
defineReferenceKernel("stopGradient", ([x]) => x.data);

defineReferenceKernel("transpose", ([x], attrs, output) => {
    const strides = stridesOf(x.shape);
    const axes = transposeAxes(attrs.axes, x.shape.length);
    // Moving along result dimension d moves along input dimension axes[d].
    const map = offsetMap(output.shape, axes.map((axis) => strides[axis]));
    const result = allocate(output);
    for (let i = 0; i < result.length; i++) {
        result[i] = x.data[map[i]];
    }
    return result;
});

defineReferenceKernel("broadcastTo", ([x], attrs, output) => {
    const map = broadcastMap(x.shape, output.shape);
    if (!map) {
        return x.data;
    }
    const result = allocate(output);
    for (let i = 0; i < result.length; i++) {
        result[i] = x.data[map[i]];
    }
    return result;
});

defineReferenceKernel("dim", ([x], attrs) => Int32Array.of(x.shape[normalizeAxis(attrs.axis, x.shape.length)]));

// --- Linear algebra ---------------------------------------------------------------------------

defineReferenceKernel("matmul", ([a, b], attrs, output) => {
    const [rows, inner] = a.shape;
    const columns = b.shape[1];
    const result = allocate(output);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < columns; j++) {
            // Summed in double precision, then rounded once when stored.
            let sum = 0;
            for (let k = 0; k < inner; k++) {
                if (wrapped) {
                    sum = (sum + Math.imul(a.data[i * inner + k], b.data[k * columns + j])) | 0;
                } else {
                    sum += a.data[i * inner + k] * b.data[k * columns + j];
                }
            }
            result[i * columns + j] = sum;
        }
    }
    return result;
});

// --- Reductions -------------------------------------------------------------------------------

function reduce(mean) {
    return ([x], attrs, output) => {
        const reduced = new Set(normalizeAxes(attrs.axes, x.shape.length));
        const keptShape = x.shape.filter((_, axis) => !reduced.has(axis));
        const keptStrides = stridesOf(keptShape);
        // Moving along a reduced axis stays on the same result element.
        let kept = 0;
        const steps = x.shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++]));
        const map = offsetMap(x.shape, steps);

        // Summed in double precision, then rounded once when stored.
        const sums = new Float64Array(sizeOf(keptShape));
        if (!mean && wrapsAt32Bits(output.dtype)) {
            for (let i = 0; i < x.data.length; i++) {
                sums[map[i]] = (sums[map[i]] + x.data[i]) | 0;
            }
        } else {
            for (let i = 0; i < x.data.length; i++) {
                sums[map[i]] += x.data[i];
            }
        }
        if (mean) {
            const count = sizeOf(x.shape.filter((_, axis) => reduced.has(axis)));
            for (let i = 0; i < sums.length; i++) {
                sums[i] /= count;
            }
        }
        const result = allocate(output);
        result.set(sums);
        return result;
    };
}

defineReferenceKernel("reduceSum", reduce(false));
defineReferenceKernel("reduceMean", reduce(true));

defineReferenceKernel("reduceMax", ([x], attrs, output) => {
    const reduced = new Set(normalizeAxes(attrs.axes, x.shape.length));
    const keptShape = x.shape.filter((_, axis) => !reduced.has(axis));
    const keptStrides = stridesOf(keptShape);
    let kept = 0;
    const steps = x.shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++]));
    const map = offsetMap(x.shape, steps);

    // Starts from the smallest value, which is also the result for an axis of size 0.
    const { kind, bits, signed } = getDType(output.dtype);
    const smallest = kind === "float" ? -Infinity : (kind === "int" && signed ? -(2 ** (bits - 1)) : 0);
    const largest = new Float64Array(sizeOf(keptShape)).fill(smallest);
    // Math.max: NaN wins, and +0 is larger than -0.
    for (let i = 0; i < x.data.length; i++) {
        largest[map[i]] = Math.max(largest[map[i]], x.data[i]);
    }
    const result = allocate(output);
    result.set(largest);
    return result;
});

// --- Convolution ------------------------------------------------------------------------------

// Images are [batch, height, width, channels], kernels [height, width, in, out]. Each result
// element is summed in double precision, in a fixed order, and rounded once when stored;
// padding adds nothing. 32-bit integers wrap as they go, as in matmul.

// Where the kernel starts for the first result position, along height and width.
function paddingOf(height, width, [kernelHeight, kernelWidth], { strides, padding }) {
    return [convolved(height, kernelHeight, strides[0], padding).before, convolved(width, kernelWidth, strides[1], padding).before];
}

// Order: kernel row, kernel column, input channel.
defineReferenceKernel("conv2d", ([x, kernel], attrs, output) => {
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = paddingOf(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                for (let o = 0; o < outChannels; o++) {
                    let sum = 0;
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
                            const kernelOffset = (i * kernelWidth + j) * inChannels * outChannels + o;
                            for (let c = 0; c < inChannels; c++) {
                                const a = x.data[xOffset + c];
                                const w = kernel.data[kernelOffset + c * outChannels];
                                sum = wrapped ? (sum + Math.imul(a, w)) | 0 : sum + a * w;
                            }
                        }
                    }
                    result[index++] = sum;
                }
            }
        }
    }
    return result;
});

// x is what a convolution gave, [batch, outHeight, outWidth, out]; the result has the
// convolution's input shape. Order: kernel row, kernel column, output channel.
defineReferenceKernel("conv2dTranspose", ([x, kernel], attrs, output) => {
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = output.shape;
    const [top, left] = paddingOf(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let b = 0; b < batch; b++) {
        for (let h = 0; h < height; h++) {
            for (let w = 0; w < width; w++) {
                for (let c = 0; c < channels; c++) {
                    let sum = 0;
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
                            const kernelOffset = ((i * kernelWidth + j) * channels + c) * outChannels;
                            for (let o = 0; o < outChannels; o++) {
                                const a = x.data[xOffset + o];
                                const k = kernel.data[kernelOffset + o];
                                sum = wrapped ? (sum + Math.imul(a, k)) | 0 : sum + a * k;
                            }
                        }
                    }
                    result[index++] = sum;
                }
            }
        }
    }
    return result;
});

// x is the convolution's input, gradient its result's; the result has the kernel's shape.
// Order: batch, result row, result column.
defineReferenceKernel("conv2dKernelGradient", ([x, gradient], attrs, output) => {
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = attrs.size;
    const [top, left] = paddingOf(height, width, attrs.size, attrs);
    const [down, across] = attrs.strides;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let i = 0; i < kernelHeight; i++) {
        for (let j = 0; j < kernelWidth; j++) {
            for (let c = 0; c < inChannels; c++) {
                for (let o = 0; o < outChannels; o++) {
                    let sum = 0;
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
                                const a = x.data[((b * height + ih) * width + iw) * inChannels + c];
                                const g = gradient.data[((b * outHeight + oh) * outWidth + ow) * outChannels + o];
                                sum = wrapped ? (sum + Math.imul(a, g)) | 0 : sum + a * g;
                            }
                        }
                    }
                    result[index++] = sum;
                }
            }
        }
    }
    return result;
});

// --- Gathering and joining --------------------------------------------------------------------

// An index that names no row picks zeros (gather) and adds nothing (scatterAdd).
defineReferenceKernel("gather", ([x, indices], attrs, output) => {
    const rows = x.shape[0];
    const width = sizeOf(x.shape.slice(1));
    const result = allocate(output);
    for (let i = 0; i < indices.data.length; i++) {
        const row = indices.data[i];
        if (row >= 0 && row < rows) {
            for (let j = 0; j < width; j++) {
                result[i * width + j] = x.data[row * width + j];
            }
        } else {
            result.fill(0, i * width, (i + 1) * width);
        }
    }
    return result;
});

// Summed in double precision in the order of the indices, then rounded once when stored.
defineReferenceKernel("scatterAdd", ([indices, values], { rows }, output) => {
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const sums = new Float64Array(rows * width);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let i = 0; i < indices.data.length; i++) {
        const row = indices.data[i];
        if (!(row >= 0 && row < rows)) {
            continue;
        }
        for (let j = 0; j < width; j++) {
            const at = row * width + j;
            sums[at] = wrapped ? (sums[at] + values.data[i * width + j]) | 0 : sums[at] + values.data[i * width + j];
        }
    }
    const result = allocate(output);
    result.set(sums);
    return result;
});

defineReferenceKernel("concat", (inputs, { axis }, output) => {
    const along = normalizeAxis(axis, output.shape.length);
    const outer = sizeOf(output.shape.slice(0, along));
    const inner = sizeOf(output.shape.slice(along + 1));
    const total = output.shape[along] * inner;
    const result = allocate(output);
    let offset = 0;
    for (const input of inputs) {
        const part = input.shape[along] * inner;
        for (let o = 0; o < outer; o++) {
            for (let k = 0; k < part; k++) {
                result[o * total + offset + k] = input.data[o * part + k];
            }
        }
        offset += part;
    }
    return result;
});

defineReferenceKernel("slice", ([x], { axis, start, size }, output) => {
    const along = normalizeAxis(axis, x.shape.length);
    const outer = sizeOf(x.shape.slice(0, along));
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    const result = allocate(output);
    for (let o = 0; o < outer; o++) {
        for (let k = 0; k < part; k++) {
            result[o * part + k] = x.data[o * whole + start * inner + k];
        }
    }
    return result;
});

// --- Random numbers ---------------------------------------------------------------------------

// See the definition in ops/definitions/random.js for the order of the numbers.
defineReferenceKernel("randomUniform", ([step], { seed, stream }, output) => {
    const result = allocate(output);
    const key = [seed, hashString(stream)];
    const counter = step.data[0];
    for (let block = 0; block * 4 < result.length; block++) {
        const words = philox([block >>> 0, Math.floor(block / 2 ** 32) >>> 0, counter, 0], key);
        for (let word = 0; word < 4 && block * 4 + word < result.length; word++) {
            result[block * 4 + word] = (words[3 - word] >>> 8) * 2 ** -24;
        }
    }
    return result;
});

// --- Quantization -----------------------------------------------------------------------------

// To the nearest integer, halfway cases to the even one (Math.round takes them upwards).
export function roundHalfEven(value) {
    const rounded = Math.round(value);
    return rounded - value === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded;
}

// x / scale, calculated in the array of the dtype the two promote to (float32 for packed floats,
// as every kernel calculates them), then rounded to the nearest integer and saturated to the
// codes' dtype; NaN gives 0.
defineReferenceKernel("quantize", ([x, scale], { dtype }, output) => {
    const quotient = castRounding(promote(x.dtype, scale.dtype));
    const { bits, signed } = getDType(dtype);
    const smallest = signed ? -(2 ** (bits - 1)) : 0;
    const largest = signed ? 2 ** (bits - 1) - 1 : 2 ** bits - 1;
    const result = allocate(output);
    const mapX = broadcastMap(x.shape, output.shape);
    const mapScale = broadcastMap(scale.shape, output.shape);
    for (let i = 0; i < result.length; i++) {
        const value = quotient(x.data[mapX ? mapX[i] : i] / scale.data[mapScale ? mapScale[i] : i]);
        result[i] = Number.isNaN(value) ? 0 : Math.min(largest, Math.max(smallest, roundHalfEven(value)));
    }
    return result;
});

// What storing a number in a float dtype does to it (quantize's quotient).
function castRounding(dtype) {
    const { array } = getDType(dtype);
    if (array === Float64Array) {
        return (value) => value;
    }
    const slot = new array(1);
    return (value) => {
        slot[0] = value;
        return slot[0];
    };
}
