// Conv2D, the 2-D convolution layer. Its kernel is [height, width, in / groups, out].

import { resolve as resolveActivation } from "../activations/index.js";
import { formatShape } from "../core/graph/shape.js";
import { HeNormal, Zeros } from "../initializers/index.js";
import { pairOf, requireImage } from "./image.js";
import { Layer, requireInitializer } from "./layer.js";

/**
 * A 2-D convolution over images [batch, height, width, channels]: `filters` kernels of
 * `kernelSize`, each looking at every channel of the pixels it covers (of its group), give the
 * channels of the result: activation(conv2d(x, kernel) + bias).
 */
export class Conv2D extends Layer {
    static typeName = "conv2d";
    static className = "Conv2D";
    static options = ["filters", "kernelSize", "strides", "padding", "dilationRate", "groups", "activation", "kernelInitializer", "biasInitializer", "useBias"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - filters:           the number of kernels, which is the number of channels of the result
     * - kernelSize:        a number, or [height, width]
     * - strides:           default 1; a number, or [down, across]
     * - padding:           "valid" (the default: the kernel stays inside the image, which
     *                      shrinks) or "same" (zeros around the image keep its size)
     * - dilationRate:      default 1; a number, or [down, across]: the step between two taps
     *                      of the kernel, which then covers more of the image with as many
     *                      weights
     * - groups:            default 1: the input channels and the filters are split into this
     *                      many groups, and each filter looks at its group's channels only
     * - activation:        a registered name or a function. Default: none (linear).
     * - kernelInitializer: default HeNormal
     * - biasInitializer:   default Zeros
     * - useBias:           default true
     */
    constructor(options = {}) {
        super(options);
        const { filters, kernelSize, strides = 1, padding = "valid", dilationRate = 1, groups = 1, activation, kernelInitializer = new HeNormal(), biasInitializer = new Zeros(), useBias = true } = options;
        if (!Number.isInteger(filters) || filters < 1) {
            throw new TypeError(`Layer "${this.name}": "filters" must be a positive integer.`);
        }
        if (padding !== "valid" && padding !== "same") {
            throw new TypeError(`Layer "${this.name}": "padding" must be "valid" or "same".`);
        }
        if (!Number.isInteger(groups) || groups < 1 || filters % groups !== 0) {
            throw new TypeError(`Layer "${this.name}": "groups" must be a positive integer that divides "filters" (${filters}).`);
        }
        requireInitializer(this, "kernelInitializer", kernelInitializer);
        requireInitializer(this, "biasInitializer", biasInitializer);
        this.filters = filters;
        this.kernelSize = pairOf(kernelSize, "kernelSize", this.name);
        this.strides = pairOf(strides, "strides", this.name);
        this.padding = padding;
        this.dilationRate = pairOf(dilationRate, "dilationRate", this.name);
        this.groups = groups;
        this.activation = resolveActivation(activation);
        this.kernelInitializer = kernelInitializer;
        this.biasInitializer = biasInitializer;
        this.useBias = Boolean(useBias);
    }

    build([inputShape]) {
        requireImage(this, inputShape);
        if (inputShape[2] % this.groups !== 0) {
            throw new RangeError(`Layer "${this.name}": the ${inputShape[2]} channels of its input ${formatShape(inputShape)} do not split into ${this.groups} groups.`);
        }
        this.kernel = this.addVariable("kernel", [...this.kernelSize, inputShape[2] / this.groups, this.filters], { "initializer": this.kernelInitializer });
        this.bias = this.useBias ? this.addVariable("bias", [this.filters], { "initializer": this.biasInitializer }) : null;
    }

    call([x], ops) {
        let output = ops.conv2d(x, ops.read(this.kernel), this.strides, this.padding, this.dilationRate, this.groups);
        if (this.bias) {
            output = ops.add(output, ops.read(this.bias));
        }
        return this.activation(output, ops);
    }
}
