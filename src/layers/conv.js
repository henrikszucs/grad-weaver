// Conv2D, the 2-D convolution layer. Its kernel is [height, width, in, out].

import { resolve as resolveActivation } from "../activations/index.js";
import { HeNormal, Zeros } from "../initializers/index.js";
import { pairOf, requireImage } from "./image.js";
import { Layer, requireInitializer } from "./layer.js";

/**
 * A 2-D convolution over images [batch, height, width, channels]: `filters` kernels of
 * `kernelSize`, each looking at every channel of the pixels it covers, give the channels of the
 * result: activation(conv2d(x, kernel) + bias).
 */
export class Conv2D extends Layer {
    static typeName = "conv2d";
    static className = "Conv2D";
    static options = ["filters", "kernelSize", "strides", "padding", "activation", "kernelInitializer", "biasInitializer", "useBias"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - filters:           the number of kernels, which is the number of channels of the result
     * - kernelSize:        a number, or [height, width]
     * - strides:           default 1; a number, or [down, across]
     * - padding:           "valid" (the default: the kernel stays inside the image, which
     *                      shrinks) or "same" (zeros around the image keep its size)
     * - activation:        a registered name or a function. Default: none (linear).
     * - kernelInitializer: default HeNormal
     * - biasInitializer:   default Zeros
     * - useBias:           default true
     */
    constructor(options = {}) {
        super(options);
        const { filters, kernelSize, strides = 1, padding = "valid", activation, kernelInitializer = new HeNormal(), biasInitializer = new Zeros(), useBias = true } = options;
        if (!Number.isInteger(filters) || filters < 1) {
            throw new TypeError(`Layer "${this.name}": "filters" must be a positive integer.`);
        }
        if (padding !== "valid" && padding !== "same") {
            throw new TypeError(`Layer "${this.name}": "padding" must be "valid" or "same".`);
        }
        requireInitializer(this, "kernelInitializer", kernelInitializer);
        requireInitializer(this, "biasInitializer", biasInitializer);
        this.filters = filters;
        this.kernelSize = pairOf(kernelSize, "kernelSize", this.name);
        this.strides = pairOf(strides, "strides", this.name);
        this.padding = padding;
        this.activation = resolveActivation(activation);
        this.kernelInitializer = kernelInitializer;
        this.biasInitializer = biasInitializer;
        this.useBias = Boolean(useBias);
    }

    build([inputShape]) {
        requireImage(this, inputShape);
        this.kernel = this.addVariable("kernel", [...this.kernelSize, inputShape[2], this.filters], { "initializer": this.kernelInitializer });
        this.bias = this.useBias ? this.addVariable("bias", [this.filters], { "initializer": this.biasInitializer }) : null;
    }

    call([x], ops) {
        let output = ops.conv2d(x, ops.read(this.kernel), this.strides, this.padding);
        if (this.bias) {
            output = ops.add(output, ops.read(this.bias));
        }
        return this.activation(output, ops);
    }
}
