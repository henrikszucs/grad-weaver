// Convolution, the class every convolution layer extends: the options they all take, and how a
// layer of one spatial axis is a conv2d (a layer of three is a conv3d, of two a conv2d). A sequence
// [batch, steps, channels] is an image [batch, 1, steps, channels], and its kernel [size, ...] one
// of a row, [1, size, ...]: exact, and it runs on every backend's kernels for images. The bias is
// added and the activation applied before the result goes back to [batch, steps, channels], so that
// a backend that runs conv2d, its bias and relu as one op (conv2dBias, ops/rewrites.js) runs a 1-D
// layer so too. A padding of numbers is the op's own (its `pads`), as PyTorch's padding is; a
// paddingMode other than zeros is a pad op before the convolution, as PyTorch's padding_mode.

import { resolve as resolveActivation } from "../../activations/index.js";
import { Zeros } from "../../initializers/index.js";
import { spatialAxes } from "../../ops/definitions/conv-shapes.js";
import { choices, paddingOf, requireSpatial, sizesOf } from "../spatial.js";
import { Layer, requireInitializer, requireRegularizer } from "../layer.js";
import { requireBoolean } from "../options.js";

// The modes of `paddingMode`, PyTorch's padding_mode, as the pad op names them.
const MODES = { "zeros": "constant", "reflect": "reflect", "replicate": "replicate", "circular": "circular" };

export class Convolution extends Layer {
    static inputCount = 1;
    static options = ["kernelSize", "strides", "padding", "paddingMode", "dilationRate", "activation", "biasInitializer", "useBias", "biasRegularizer"];
    // Each layer's spatial axes (1, 2 or 3), and the paddings it takes by name.
    static rank = 2;
    static paddings = ["valid", "same"];

    /**
     * @param options the layer options, and
     * - kernelSize:      a number, or one per spatial axis
     * - strides:         default 1; a number, or one per spatial axis
     * - padding:         "valid" (the default: the kernel stays inside the input, which shrinks)
     *                    or "same" (zeros around it keep its size, with strides of 1); 1-D
     *                    convolutions also "causal" (all the zeros before the first step, so
     *                    that no step sees a later one); or the zeros before and after each axis,
     *                    as ZeroPadding's padding (a number for every side, as PyTorch's)
     * - paddingMode:     "zeros" (the default), "reflect", "replicate" or "circular": what the
     *                    padding holds, as PyTorch's padding_mode
     * - dilationRate:    default 1; a number, or one per spatial axis: the step between two taps
     *                    of the kernel
     * - activation:      a registered name or a function. Default: none (linear).
     * - biasInitializer: default Zeros
     * - useBias:         default true
     * - biasRegularizer: a term of the bias that training minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { rank, paddings } = this.constructor;
        const { kernelSize, strides = 1, padding = "valid", paddingMode = "zeros", dilationRate = 1, activation, biasInitializer = new Zeros(), useBias = true } = options;
        this.kernelSize = sizesOf(kernelSize, "kernelSize", this.name, rank);
        this.strides = sizesOf(strides, "strides", this.name, rank);
        this.padding = paddingOf(padding, this.name, rank, paddings);
        if (!Object.hasOwn(MODES, paddingMode)) {
            throw new TypeError(`Layer "${this.name}": "paddingMode" must be ${choices(Object.keys(MODES))}.`);
        }
        this.paddingMode = paddingMode;
        this.dilationRate = sizesOf(dilationRate, "dilationRate", this.name, rank);
        this.activation = resolveActivation(activation);
        this.biasInitializer = requireInitializer(this, "biasInitializer", biasInitializer);
        this.useBias = requireBoolean(this, "useBias", useBias);
        this.biasRegularizer = requireRegularizer(this, "biasRegularizer", options.biasRegularizer);
    }

    // The channels of an input, after checking that it has this layer's spatial axes.
    channelsOf(inputShape) {
        requireSpatial(this, inputShape, this.constructor.rank);
        return inputShape.at(-1);
    }

    // The bias, `units` values, where the layer has one.
    addBias(units) {
        this.bias = this.useBias ? this.addVariable("bias", [units], { "initializer": this.biasInitializer, "regularizer": this.biasRegularizer }) : null;
    }

    // The op's strides, padding, dilations and pads for this layer: of an image of height 1 for a
    // 1-D layer, whose "causal" padding puts (size - 1) · dilation zeros before the first step. A
    // padding of numbers is the op's pads.
    settings() {
        const { rank } = this.constructor;
        const lifted = (values) => (rank === 1 ? [1, values[0]] : values);
        const pairs = this.padding === "causal" ? [[(this.kernelSize[0] - 1) * this.dilationRate[0], 0]] : Array.isArray(this.padding) ? this.padding : null;
        return {
            "strides": lifted(this.strides),
            "padding": pairs === null ? this.padding : "valid",
            "dilations": lifted(this.dilationRate),
            "pads": pairs === null ? null : [...(rank === 1 ? [0, 0] : []), ...pairs.flat()]
        };
    }

    /**
     * The input as the op takes it (lift()) and the op's settings (settings()). With a paddingMode
     * other than "zeros", the input padded in that mode by the pad op, as the settings would pad
     * it, and the op left with nothing to pad.
     */
    prepared(x, ops) {
        const image = this.lift(x, ops);
        const settings = this.settings();
        if (this.paddingMode === "zeros") {
            return { image, settings };
        }
        const kernel = this.constructor.rank === 1 ? [1, this.kernelSize[0]] : this.kernelSize;
        const pads = spatialAxes(image.shape.slice(1, -1), kernel, settings).flatMap(({ before, after }) => [before, after]);
        return { "image": ops.pad(image, [0, 0, ...pads, 0, 0], MODES[this.paddingMode]), "settings": { ...settings, "padding": "valid", "pads": null } };
    }

    // The padding as a message names it.
    paddingName() {
        return typeof this.padding === "string" ? `"${this.padding}"` : `[${this.padding.map((pair) => `[${pair.join(", ")}]`).join(", ")}]`;
    }

    // The input as an image: a 1-D layer's [batch, steps, channels] as [batch, 1, steps, channels].
    lift(x, ops) {
        return this.constructor.rank === 1 ? ops.reshape(x, [x.shape[0], 1, ...x.shape.slice(1)]) : x;
    }

    // A kernel variable as the op takes it: a 1-D layer's [size, in, out] as [1, size, in, out].
    kernelOf(variable, ops) {
        const kernel = ops.read(variable);
        return this.constructor.rank === 1 ? ops.reshape(kernel, [1, ...kernel.shape]) : kernel;
    }

    // The layer's result from the op's: the bias added and the activation applied, then a 1-D
    // layer's [batch, 1, steps, filters] as [batch, steps, filters].
    finish(output, ops) {
        const activated = this.activation(this.bias ? ops.add(output, ops.read(this.bias)) : output, ops);
        return this.constructor.rank === 1 ? ops.reshape(activated, [activated.shape[0], ...activated.shape.slice(2)]) : activated;
    }
}
