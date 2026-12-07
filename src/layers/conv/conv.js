// Conv1D and Conv2D, the convolution layers: conv2d (a 1-D one at height 1), with dilations and
// groups. Their kernels are [size, in / groups, filters] and [height, width, in / groups, filters],
// as Keras's and PyTorch's (permuted) are.

import { formatShape } from "../../core/graph/shape.js";
import { HeNormal } from "../../initializers/index.js";
import { requireInitializer } from "../layer.js";
import { Convolution, requireCount } from "./convolution.js";

/**
 * A convolution: `filters` kernels, each looking at every channel of its group in the positions
 * it covers, give the channels of the result: activation(conv2d(x, kernel) + bias).
 */
class Conv extends Convolution {
    static options = ["filters", "groups", "kernelInitializer"];

    /**
     * @param options the options of Convolution (convolution.js), and
     * - filters:           the number of kernels, which is the number of channels of the result
     * - groups:            default 1: the input channels and the filters are split into this
     *                      many groups, and each filter looks at its group's channels only
     * - kernelInitializer: default HeNormal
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
    }

    build([inputShape]) {
        const channels = this.channelsOf(inputShape);
        if (channels % this.groups !== 0) {
            throw new RangeError(`Layer "${this.name}": the ${channels} channels of its input ${formatShape(inputShape)} do not split into ${this.groups} groups.`);
        }
        this.kernel = this.addVariable("kernel", [...this.kernelSize, channels / this.groups, this.filters], { "initializer": this.kernelInitializer });
        this.addBias(this.filters);
    }

    call([x], ops) {
        const { strides, padding, dilations, pads } = this.settings();
        return this.finish(ops.conv2d(this.lift(x, ops), this.kernelOf(this.kernel, ops), strides, padding, dilations, this.groups, pads), ops);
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
