// Conv1D, Conv2D and Conv3D, the convolution layers: conv2d (a 1-D one at height 1) and conv3d,
// with dilations and groups. Their kernels are [...size, in / groups, filters] (size: [size],
// [height, width] or [depth, height, width]), as Keras's and PyTorch's (permuted) are.

import { formatShape } from "../../core/graph/shape.js";
import { HeNormal } from "../../initializers/index.js";
import { requireInitializer, requireRegularizer } from "../layer.js";
import { requireCount } from "../options.js";
import { Convolution } from "./convolution.js";

/**
 * A convolution: `filters` kernels, each looking at every channel of its group in the positions
 * it covers, give the channels of the result: activation(conv2d(x, kernel) + bias), or conv3d's.
 */
class Conv extends Convolution {
    static options = ["filters", "groups", "kernelInitializer", "kernelRegularizer"];

    /**
     * @param options the options of Convolution (convolution.js), and
     * - filters:           the number of kernels, which is the number of channels of the result
     * - groups:            default 1: the input channels and the filters are split into this
     *                      many groups, and each filter looks at its group's channels only
     * - kernelInitializer: default HeNormal
     * - kernelRegularizer: a term of the kernel that training minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { filters, groups = 1, kernelInitializer = new HeNormal() } = options;
        this.filters = requireCount(this, "filters", filters);
        if (!Number.isInteger(groups) || groups < 1 || filters % groups !== 0) {
            throw new TypeError(`Layer "${this.name}": "groups" must be a positive integer that divides "filters" (${filters}).`);
        }
        this.groups = groups;
        this.kernelInitializer = requireInitializer(this, "kernelInitializer", kernelInitializer);
        this.kernelRegularizer = requireRegularizer(this, "kernelRegularizer", options.kernelRegularizer);
    }

    build([inputShape]) {
        const channels = this.channelsOf(inputShape);
        if (channels % this.groups !== 0) {
            throw new RangeError(`Layer "${this.name}": the ${channels} channels of its input ${formatShape(inputShape)} do not split into ${this.groups} groups.`);
        }
        this.kernel = this.addVariable("kernel", [...this.kernelSize, channels / this.groups, this.filters], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer });
        this.addBias(this.filters);
    }

    call([x], ops) {
        const { image, settings } = this.prepared(x, ops);
        const { strides, padding, dilations, pads } = settings;
        const kernel = this.kernelOf(this.kernel, ops);
        const convolved = this.constructor.rank === 3 ? ops.conv3d(image, kernel, strides, padding, dilations, this.groups, pads) : ops.conv2d(image, kernel, strides, padding, dilations, this.groups, pads);
        return this.finish(convolved, ops);
    }
}

/** A 1-D convolution over sequences [batch, steps, channels]; its padding may be "causal". */
export class Conv1D extends Conv {
    static typeName = "conv1d";
    static className = "Conv1D";
    static options = [];
    static rank = 1;
    static paddings = ["valid", "same", "causal"];
}

/** A 2-D convolution over images [batch, height, width, channels]. */
export class Conv2D extends Conv {
    static typeName = "conv2d";
    static className = "Conv2D";
    static options = [];
    static rank = 2;
}

/**
 * A 3-D convolution over volumes [batch, depth, height, width, channels]: clips of frames, scans.
 * conv3d is composite, a conv2d per depth tap of the kernel (ops/definitions/composite/conv3d.js).
 */
export class Conv3D extends Conv {
    static typeName = "conv3d";
    static className = "Conv3D";
    static options = [];
    static rank = 3;
}
