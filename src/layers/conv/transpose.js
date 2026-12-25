// Conv1DTranspose, Conv2DTranspose and Conv3DTranspose, the transposed convolution layers (also
// called deconvolutions), which make sequences, images and volumes larger: conv2dTranspose and
// conv3dTranspose, with the size of the result and the padding worked out as Keras works them
// out, or from a padding of numbers as PyTorch's ConvTranspose does. Their kernels are [...size,
// filters, in], as Keras's are.

import { HeNormal } from "../../initializers/index.js";
import { sizesOf } from "../spatial.js";
import { requireInitializer, requireRegularizer } from "../layer.js";
import { requireCount } from "../options.js";
import { Convolution } from "./convolution.js";

/**
 * Along one axis of `size` inputs: the size of the result, and the padding [before, after] of the
 * convolution whose transpose this is, as Keras works them out from the kernel's size, the
 * stride, the dilation, the padding and the output padding (null: what the padding gives). Keras
 * sees the result as a convolution of the input spread out by the stride, with `left` zeros
 * before and `right` after; its first tap lands `span - 1 - left` before the result's first
 * element. `after` is what the convolution of the result needs to give `size` positions again.
 */
function transposedAxis(size, kernel, stride, dilation, padding, outputPadding) {
    const span = (kernel - 1) * dilation + 1;
    let left, right;
    if (padding === "valid") {
        left = span - 1;
        right = span - 1 + (outputPadding ?? Math.max(span, stride) - span);
    } else {
        const total = outputPadding === null ? stride + span - 2 : span + (span % 2) - 2 + outputPadding;
        left = Math.min(Math.ceil(total / 2), span - 1);
        right = total - left;
    }
    return { "out": (size - 1) * stride + 2 + left + right - span, "before": span - 1 - left, "after": Math.max(0, span - 1 - right) };
}

/**
 * Along one axis of `size` inputs, as PyTorch's ConvTranspose works it out: [before, after] the
 * zeros of the convolution whose transpose this is, around the result, which has (size - 1) ·
 * stride + span - before - after + outputPadding positions.
 */
function paddedAxis(size, kernel, stride, dilation, [before, after], outputPadding) {
    const span = (kernel - 1) * dilation + 1;
    return { "out": (size - 1) * stride + span - before - after + outputPadding, before, after };
}

/**
 * A transposed convolution: each position of the input spreads its channels over the positions
 * the kernel covers, `strides` apart, which gives `filters` channels: activation(conv2dTranspose(x,
 * kernel) + bias), or conv3dTranspose's. It is the gradient of a convolution with the same settings with respect to its
 * input, and the result is as large as that convolution's input was.
 */
class ConvTranspose extends Convolution {
    static options = ["filters", "outputPadding", "kernelInitializer", "kernelRegularizer"];

    /**
     * @param options the options of Convolution (convolution.js), but for "causal" and a
     *   paddingMode other than "zeros"; a padding of numbers is that of the convolution whose
     *   transpose this is, as PyTorch's ConvTranspose padding; and
     * - filters:           the number of channels of the result
     * - outputPadding:     default null; a number, or one per spatial axis, each less than its
     *                      stride: what the result gets after the end, beyond what the padding
     *                      gives. With strides above 1, sizes that convolve to the same input
     *                      size differ in it. Null: what the padding gives (the input's size
     *                      times the stride for "same"; none after a padding of numbers).
     * - kernelInitializer: default HeNormal
     * - kernelRegularizer: a term of the kernel that training minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { filters, outputPadding = null, kernelInitializer = new HeNormal() } = options;
        if (this.paddingMode !== "zeros") {
            throw new TypeError(`Layer "${this.name}": a transposed convolution pads with zeros alone ("paddingMode" "zeros"), as PyTorch's does.`);
        }
        this.filters = requireCount(this, "filters", filters);
        this.outputPadding = outputPadding === null ? null : sizesOf(outputPadding, "outputPadding", this.name, this.constructor.rank, 0);
        if (this.outputPadding !== null && this.outputPadding.some((pad, axis) => pad >= this.strides[axis])) {
            throw new TypeError(`Layer "${this.name}": "outputPadding" [${this.outputPadding.join(", ")}] must be less than "strides" [${this.strides.join(", ")}] on every axis.`);
        }
        this.kernelInitializer = requireInitializer(this, "kernelInitializer", kernelInitializer);
        this.kernelRegularizer = requireRegularizer(this, "kernelRegularizer", options.kernelRegularizer);
    }

    build([inputShape]) {
        const channels = this.channelsOf(inputShape);
        this.kernel = this.addVariable("kernel", [...this.kernelSize, this.filters, channels], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer });
        this.addBias(this.filters);
    }

    call([x], ops) {
        const image = this.lift(x, ops);
        const axes = this.kernelSize.map((kernel, axis) => (Array.isArray(this.padding)
            ? paddedAxis(x.shape[axis + 1], kernel, this.strides[axis], this.dilationRate[axis], this.padding[axis], this.outputPadding?.[axis] ?? 0)
            : transposedAxis(x.shape[axis + 1], kernel, this.strides[axis], this.dilationRate[axis], this.padding, this.outputPadding?.[axis] ?? null)));
        if (axes.some(({ out }) => out < 1)) {
            throw new RangeError(`Layer "${this.name}": with kernelSize [${this.kernelSize.join(", ")}], strides [${this.strides.join(", ")}], padding ${this.paddingName()}${this.outputPadding === null ? "" : ` and outputPadding [${this.outputPadding.join(", ")}]`}, an input of [${x.shape.slice(1, -1).join(", ")}] positions gives a result of [${axes.map(({ out }) => out).join(", ")}].`);
        }
        // A 1-D layer's image is one row high: a result of one row, without padding.
        const rows = this.constructor.rank === 1 ? [{ "out": 1, "before": 0, "after": 0 }, ...axes] : axes;
        const { strides, dilations } = this.settings();
        const size = rows.map(({ out }) => out);
        const pads = rows.flatMap(({ before, after }) => [before, after]);
        const kernel = this.kernelOf(this.kernel, ops);
        const spread = this.constructor.rank === 3 ? ops.conv3dTranspose(image, kernel, size, strides, "valid", dilations, 1, pads) : ops.conv2dTranspose(image, kernel, size, strides, "valid", dilations, 1, pads);
        return this.finish(spread, ops);
    }
}

/** A transposed 1-D convolution over sequences [batch, steps, channels]. */
export class Conv1DTranspose extends ConvTranspose {
    static typeName = "conv1dTranspose";
    static className = "Conv1DTranspose";
    static options = [];
    static rank = 1;
}

/** A transposed 2-D convolution over images [batch, height, width, channels]. */
export class Conv2DTranspose extends ConvTranspose {
    static typeName = "conv2dTranspose";
    static className = "Conv2DTranspose";
    static options = [];
    static rank = 2;
}

/** A transposed 3-D convolution over volumes [batch, depth, height, width, channels]. */
export class Conv3DTranspose extends ConvTranspose {
    static typeName = "conv3dTranspose";
    static className = "Conv3DTranspose";
    static options = [];
    static rank = 3;
}
