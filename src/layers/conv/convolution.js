// Convolution, the class every convolution layer extends: the options they all take, and how a
// layer of one spatial axis is a conv2d. A sequence [batch, steps, channels] is an image
// [batch, 1, steps, channels], and its kernel [size, ...] one of a row, [1, size, ...]: exact,
// and it runs on every backend's kernels for images. The bias is added and the activation applied
// before the result goes back to [batch, steps, channels], so that a backend that runs conv2d,
// its bias and relu as one op (conv2dBias, ops/rewrites.js) runs a 1-D layer so too.

import { resolve as resolveActivation } from "../../activations/index.js";
import { Zeros } from "../../initializers/index.js";
import { requireImage, requireSequence, sizesOf } from "../image.js";
import { Layer, requireInitializer } from "../layer.js";

// "a", "b" or "c".
const choices = (names) => names.map((name) => `"${name}"`).join(", ").replace(/, ([^,]*)$/, " or $1");

export class Convolution extends Layer {
    static inputCount = 1;
    static options = ["kernelSize", "strides", "padding", "dilationRate", "activation", "biasInitializer", "useBias"];
    // Each layer's spatial axes (1 or 2), and the paddings it takes.
    static rank = 2;
    static paddings = ["valid", "same"];

    /**
     * @param options the layer options, and
     * - kernelSize:      a number, or one per spatial axis
     * - strides:         default 1; a number, or one per spatial axis
     * - padding:         "valid" (the default: the kernel stays inside the input, which shrinks)
     *                    or "same" (zeros around it keep its size, with strides of 1); 1-D
     *                    convolutions also "causal" (all the zeros before the first step, so
     *                    that no step sees a later one)
     * - dilationRate:    default 1; a number, or one per spatial axis: the step between two taps
     *                    of the kernel
     * - activation:      a registered name or a function. Default: none (linear).
     * - biasInitializer: default Zeros
     * - useBias:         default true
     */
    constructor(options = {}) {
        super(options);
        const { rank, paddings } = this.constructor;
        const { kernelSize, strides = 1, padding = "valid", dilationRate = 1, activation, biasInitializer = new Zeros(), useBias = true } = options;
        this.kernelSize = sizesOf(kernelSize, "kernelSize", this.name, rank);
        this.strides = sizesOf(strides, "strides", this.name, rank);
        if (!paddings.includes(padding)) {
            throw new TypeError(`Layer "${this.name}": "padding" must be ${choices(paddings)}.`);
        }
        this.padding = padding;
        this.dilationRate = sizesOf(dilationRate, "dilationRate", this.name, rank);
        this.activation = resolveActivation(activation);
        this.biasInitializer = requireInitializer(this, "biasInitializer", biasInitializer);
        this.useBias = Boolean(useBias);
    }

    // The channels of an input, after checking that it has this layer's spatial axes.
    channelsOf(inputShape) {
        if (this.constructor.rank === 1) {
            requireSequence(this, inputShape);
        } else {
            requireImage(this, inputShape);
        }
        return inputShape.at(-1);
    }

    // The bias, `units` values, where the layer has one.
    addBias(units) {
        this.bias = this.useBias ? this.addVariable("bias", [units], { "initializer": this.biasInitializer }) : null;
    }

    // conv2d's strides, padding, dilations and pads for this layer: of an image of height 1 for a
    // 1-D layer, whose "causal" padding puts (size - 1) · dilation zeros before the first step.
    settings() {
        const lifted = (values) => (this.constructor.rank === 1 ? [1, values[0]] : values);
        const causal = this.padding === "causal";
        return {
            "strides": lifted(this.strides),
            "padding": causal ? "valid" : this.padding,
            "dilations": lifted(this.dilationRate),
            "pads": causal ? [0, 0, (this.kernelSize[0] - 1) * this.dilationRate[0], 0] : null
        };
    }

    // The input as an image: a 1-D layer's [batch, steps, channels] as [batch, 1, steps, channels].
    lift(x, ops) {
        return this.constructor.rank === 1 ? ops.reshape(x, [x.shape[0], 1, ...x.shape.slice(1)]) : x;
    }

    // A kernel variable as conv2d takes it: a 1-D layer's [size, in, out] as [1, size, in, out].
    kernelOf(variable, ops) {
        const kernel = ops.read(variable);
        return this.constructor.rank === 1 ? ops.reshape(kernel, [1, ...kernel.shape]) : kernel;
    }

    // The layer's result from conv2d's: the bias added and the activation applied, then a 1-D
    // layer's [batch, 1, steps, filters] as [batch, steps, filters].
    finish(output, ops) {
        const activated = this.activation(this.bias ? ops.add(output, ops.read(this.bias)) : output, ops);
        return this.constructor.rank === 1 ? ops.reshape(activated, [activated.shape[0], ...activated.shape.slice(2)]) : activated;
    }
}

// Checks a number of filters (or of channels a layer makes from each): a whole number from 1 up.
export function requireCount(layer, name, value) {
    if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`Layer "${layer.name}": "${name}" must be a positive integer.`);
    }
    return value;
}
