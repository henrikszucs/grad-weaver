// Public gw.layers.

import { resolve as resolveActivation } from "../activations/index.js";
import { BATCH } from "../core/graph/batch.js";
import { formatShape, sizeOf } from "../core/graph/shape.js";
import { HeNormal, Initializer, Zeros } from "../initializers/index.js";
import { Layer } from "./layer.js";

export { Layer };

// A model input. Passes its value through unchanged.
export class Input extends Layer {
    static typeName = "input";
    static inputCount = 1;

    constructor(options = {}) {
        if (options.shape === undefined) {
            throw new TypeError("An Input layer needs a \"shape\" (without the batch dimension).");
        }
        super(options);
    }

    call([x]) {
        return x;
    }
}

// Turns each sample into one row of values: [batch, a, b, ...] becomes [batch, a * b * ...].
export class Flatten extends Layer {
    static typeName = "flatten";
    static inputCount = 1;

    call([x], ops) {
        return ops.reshape(x, [BATCH, sizeOf(x.shape.slice(1))]);
    }
}

// A fully connected layer: activation(x * kernel + bias).
export class Dense extends Layer {
    static typeName = "dense";
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - units:             number of outputs
     * - activation:        a registered name or a function (x, ops) => value. Default: none.
     * - kernelInitializer: default HeNormal
     * - biasInitializer:   default Zeros
     * - useBias:           default true
     */
    constructor(options = {}) {
        super(options);
        const { units, activation, kernelInitializer = new HeNormal(), biasInitializer = new Zeros(), useBias = true } = options;
        if (!Number.isInteger(units) || units < 1) {
            throw new TypeError(`Layer "${this.name}": "units" must be a positive integer.`);
        }
        for (const [option, initializer] of [["kernelInitializer", kernelInitializer], ["biasInitializer", biasInitializer]]) {
            if (!(initializer instanceof Initializer)) {
                throw new TypeError(`Layer "${this.name}": "${option}" must be an initializer, e.g. new gw.initializers.HeNormal().`);
            }
        }
        this.units = units;
        // Resolved here, so that an unknown name fails where the layer is created.
        this.activation = resolveActivation(activation);
        this.kernelInitializer = kernelInitializer;
        this.biasInitializer = biasInitializer;
        this.useBias = Boolean(useBias);
    }

    build([inputShape]) {
        if (inputShape.length !== 1) {
            throw new RangeError(`Layer "${this.name}" needs a flat input (one dimension besides the batch), but got ${formatShape(inputShape)}. Put a Flatten layer in front.`);
        }
        this.kernel = this.addVariable("kernel", [inputShape[0], this.units], { "initializer": this.kernelInitializer });
        this.bias = this.useBias ? this.addVariable("bias", [this.units], { "initializer": this.biasInitializer }) : null;
    }

    call([x], ops) {
        let output = ops.matmul(x, ops.read(this.kernel));
        if (this.bias) {
            output = ops.add(output, ops.read(this.bias));
        }
        return this.activation(output, ops);
    }
}

// A size given as one number for both axes, or as [height, width].
function pairOf(value, name, layer) {
    const pair = typeof value === "number" ? [value, value] : value;
    if (!Array.isArray(pair) || pair.length !== 2 || !pair.every((size) => Number.isInteger(size) && size >= 1)) {
        throw new TypeError(`Layer "${layer}": "${name}" must be a whole number of at least 1, or two of them as [height, width].`);
    }
    return [...pair];
}

// An image input: [batch, height, width, channels].
function requireImage(layer, shape) {
    if (shape.length !== 3) {
        throw new RangeError(`Layer "${layer.name}" needs images of shape [height, width, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

/**
 * A 2-D convolution over images [batch, height, width, channels]: `filters` kernels of
 * `kernelSize`, each looking at every channel of the pixels it covers, give the channels of the
 * result: activation(conv2d(x, kernel) + bias).
 */
export class Conv2D extends Layer {
    static typeName = "conv2d";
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
        for (const [option, initializer] of [["kernelInitializer", kernelInitializer], ["biasInitializer", biasInitializer]]) {
            if (!(initializer instanceof Initializer)) {
                throw new TypeError(`Layer "${this.name}": "${option}" must be an initializer, e.g. new gw.initializers.HeNormal().`);
            }
        }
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

// Pooling over windows that do not overlap: the image is reshaped so that each window gets two
// axes of its own, which are then reduced. The height and width must be multiples of the window.
class Pooling2D extends Layer {
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - poolSize: the window, a number or [height, width]. Default 2. The window moves by its own
     *             size, so windows do not overlap.
     */
    constructor(options = {}) {
        super(options);
        this.poolSize = pairOf(options.poolSize ?? 2, "poolSize", this.name);
    }

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        const [batch, height, width, channels] = x.shape;
        const [down, across] = this.poolSize;
        if (height % down !== 0 || width % across !== 0) {
            throw new RangeError(`Layer "${this.name}" needs a height and width that are multiples of its window ${down} x ${across}, but the image is ${height} x ${width}. Windows that overlap or leave a rest are planned.`);
        }
        const windows = ops.reshape(x, [batch, height / down, down, width / across, across, channels]);
        return this.reduce(ops, windows, [2, 4]);
    }
}

// The largest value of each window and channel. Values that tie for the largest share its gradient.
export class MaxPooling2D extends Pooling2D {
    static typeName = "maxPooling2d";

    reduce(ops, windows, axes) {
        return ops.reduceMax(windows, axes);
    }
}

// The mean of each window and channel.
export class AveragePooling2D extends Pooling2D {
    static typeName = "averagePooling2d";

    reduce(ops, windows, axes) {
        return ops.reduceMean(windows, axes);
    }
}

// The mean of each channel over the whole image: [batch, height, width, channels] becomes
// [batch, channels].
export class GlobalAveragePooling2D extends Layer {
    static typeName = "globalAveragePooling2d";
    static inputCount = 1;

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        return ops.reduceMean(x, [1, 2]);
    }
}

// The largest value of each channel over the whole image: [batch, channels].
export class GlobalMaxPooling2D extends Layer {
    static typeName = "globalMaxPooling2d";
    static inputCount = 1;

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        return ops.reduceMax(x, [1, 2]);
    }
}
