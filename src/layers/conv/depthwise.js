// DepthwiseConv1D and DepthwiseConv2D: a convolution of each channel on its own, conv2d with as
// many groups as channels. SeparableConv1D and SeparableConv2D: a depthwise convolution, then a
// pointwise one (1 x 1, which mixes the channels), then the bias: two conv2d ops, as layers.
//
// A depthwise kernel is conv2d's of as many groups as channels, [size, 1, channels · multiplier]
// or [height, width, 1, channels · multiplier]: result channel c · multiplier + m is input channel
// c's m-th. It holds Keras's [height, width, channels, multiplier] in the same order, with
// conv2d's shape, so that HeNormal counts the taps of one channel as a kernel element's inputs
// and quantizing (model/quantize.js) gives each result channel its own scale.

import { HeNormal } from "../../initializers/index.js";
import { requireInitializer, requireRegularizer } from "../layer.js";
import { requireCount } from "../options.js";
import { Convolution } from "./convolution.js";

// The depthwise part both kinds share: its option, its kernel, and its conv2d.
class Depthwise extends Convolution {
    static options = ["depthMultiplier", "depthwiseInitializer", "depthwiseRegularizer"];

    /**
     * @param options the options of Convolution (convolution.js), and
     * - depthMultiplier:      default 1: the channels of the result for each input channel
     * - depthwiseInitializer: default HeNormal
     * - depthwiseRegularizer: a term of the depthwise kernel that training minimises. Default:
     *                         none.
     */
    constructor(options = {}) {
        super(options);
        const { depthMultiplier = 1, depthwiseInitializer = new HeNormal() } = options;
        this.depthMultiplier = requireCount(this, "depthMultiplier", depthMultiplier);
        this.depthwiseInitializer = requireInitializer(this, "depthwiseInitializer", depthwiseInitializer);
        this.depthwiseRegularizer = requireRegularizer(this, "depthwiseRegularizer", options.depthwiseRegularizer);
    }

    // The depthwise kernel, named `name`, for an input of `channels`.
    addDepthwiseKernel(name, channels) {
        return this.addVariable(name, [...this.kernelSize, 1, channels * this.depthMultiplier], { "initializer": this.depthwiseInitializer, "regularizer": this.depthwiseRegularizer });
    }

    // Each channel of x convolved on its own with its part of `kernel`.
    depthwise(x, kernel, ops) {
        const { image, settings } = this.prepared(x, ops);
        const { strides, padding, dilations, pads } = settings;
        return ops.conv2d(image, this.kernelOf(kernel, ops), strides, padding, dilations, x.shape.at(-1), pads);
    }
}

/**
 * A depthwise convolution: each input channel convolved on its own with `depthMultiplier`
 * kernels, which give its channels of the result: activation(conv2d(x, kernel, groups:
 * channels) + bias).
 */
class DepthwiseConv extends Depthwise {
    static options = [];

    build([inputShape]) {
        const channels = this.channelsOf(inputShape);
        this.kernel = this.addDepthwiseKernel("kernel", channels);
        this.addBias(channels * this.depthMultiplier);
    }

    call([x], ops) {
        return this.finish(this.depthwise(x, this.kernel, ops), ops);
    }
}

/**
 * A depthwise separable convolution: a depthwise convolution, then a pointwise 1 x 1 convolution
 * of its channels to `filters`, then the bias and the activation. It does about what a
 * convolution of the same kernel does, with far fewer weights and multiplications.
 */
class SeparableConv extends Depthwise {
    static options = ["filters", "pointwiseInitializer", "pointwiseRegularizer"];

    /**
     * @param options the options of the depthwise part (above), and
     * - filters:              the number of channels of the result
     * - pointwiseInitializer: default HeNormal
     * - pointwiseRegularizer: a term of the pointwise kernel that training minimises. Default:
     *                         none.
     */
    constructor(options = {}) {
        super(options);
        const { filters, pointwiseInitializer = new HeNormal() } = options;
        this.filters = requireCount(this, "filters", filters);
        this.pointwiseInitializer = requireInitializer(this, "pointwiseInitializer", pointwiseInitializer);
        this.pointwiseRegularizer = requireRegularizer(this, "pointwiseRegularizer", options.pointwiseRegularizer);
    }

    build([inputShape]) {
        const channels = this.channelsOf(inputShape);
        this.depthwiseKernel = this.addDepthwiseKernel("depthwiseKernel", channels);
        const pointwise = [...this.kernelSize.map(() => 1), channels * this.depthMultiplier, this.filters];
        this.pointwiseKernel = this.addVariable("pointwiseKernel", pointwise, { "initializer": this.pointwiseInitializer, "regularizer": this.pointwiseRegularizer });
        this.addBias(this.filters);
    }

    call([x], ops) {
        const mixed = ops.conv2d(this.depthwise(x, this.depthwiseKernel, ops), this.kernelOf(this.pointwiseKernel, ops), [1, 1], "valid");
        return this.finish(mixed, ops);
    }
}

/** A depthwise 1-D convolution over sequences [batch, steps, channels]. */
export class DepthwiseConv1D extends DepthwiseConv {
    static typeName = "depthwiseConv1d";
    static className = "DepthwiseConv1D";
    static options = [];
    static rank = 1;
}

/** A depthwise 2-D convolution over images [batch, height, width, channels]. */
export class DepthwiseConv2D extends DepthwiseConv {
    static typeName = "depthwiseConv2d";
    static className = "DepthwiseConv2D";
    static options = [];
    static rank = 2;
}

/** A depthwise separable 1-D convolution over sequences [batch, steps, channels]. */
export class SeparableConv1D extends SeparableConv {
    static typeName = "separableConv1d";
    static className = "SeparableConv1D";
    static options = [];
    static rank = 1;
}

/** A depthwise separable 2-D convolution over images [batch, height, width, channels]. */
export class SeparableConv2D extends SeparableConv {
    static typeName = "separableConv2d";
    static className = "SeparableConv2D";
    static options = [];
    static rank = 2;
}
