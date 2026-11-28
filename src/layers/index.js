// Public gw.layers.

import { resolve as resolveActivation } from "../activations/index.js";
import { getDType, promote } from "../core/dtype.js";
import { BATCH } from "../core/graph/batch.js";
import { formatShape, normalizeAxis, sizeOf } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { HeNormal, Initializer, Ones, RandomUniform, Zeros } from "../initializers/index.js";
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

// --- Regularization and normalization ---------------------------------------------------------

/**
 * While the model trains, sets a share of its input to zero (`rate`) and scales the rest up by
 * 1 / (1 - rate), so that sums keep their expected size. Otherwise it passes its input through.
 * Which values it drops follows the seed, the layer (its name if it was given one, its position
 * in the model otherwise), the training step and the position of each value: the same on every
 * backend, and again after a checkpoint is resumed.
 */
export class Dropout extends Layer {
    static typeName = "dropout";
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - rate: the share of values set to zero, from 0 up to, but not including, 1
     * - seed: default 0
     */
    constructor(options = {}) {
        super(options);
        const { rate, seed = 0 } = options;
        if (typeof rate !== "number" || !(rate >= 0 && rate < 1)) {
            throw new TypeError(`Layer "${this.name}": "rate" must be a number from 0 up to, but not including, 1.`);
        }
        this.rate = rate;
        this.seed = requireSeed(seed, `Layer "${this.name}": "seed"`);
    }

    call([x], ops, context) {
        if (!context.training || this.rate === 0) {
            return x;
        }
        if (getDType(x.dtype).kind !== "float") {
            throw new TypeError(`Layer "${this.name}" drops float values, but its input is ${x.dtype}.`);
        }
        // A value is dropped where its draw, uniform in [0, 1), is below the rate.
        const draws = context.randomUniform(x.shape, { "seed": this.seed });
        const dropped = ops.select(ops.greater(this.rate, draws), 0, ops.mul(x, 1 / (1 - this.rate)));
        // A packed float is scaled in float32; the result keeps the input's dtype.
        return dropped.dtype === x.dtype ? dropped : ops.cast(dropped, x.dtype);
    }
}

// The axis of a normalization layer, given over the whole input with the batch dimension first
// (as in Keras: -1 is the last axis), as an axis of an input of `rank` dimensions.
function featureAxis(layer, axis, rank) {
    const along = normalizeAxis(axis, rank);
    if (along === 0) {
        throw new RangeError(`Layer "${layer.name}": "axis" cannot be the batch dimension.`);
    }
    return along;
}

// What a normalization layer calculates on: its input in a native float (float16, float32 or
// float64), which the normalize op needs; integers and narrow floats become float32.
function normalizable(ops, x) {
    const { kind, packed } = getDType(x.dtype);
    return kind === "float" && !packed ? x : ops.cast(x, "float32");
}

// A variable of a normalization layer in the dtype it calculates in, or a constant if the layer
// has none (center or scale turned off). `shape` makes it broadcast along the right axes.
function parameterOf(ops, variable, fallback, dtype, shape) {
    if (!variable) {
        return ops.constant(fallback, [], dtype);
    }
    const value = ops.read(variable);
    return ops.reshape(value.dtype === dtype ? value : ops.cast(value, dtype), shape);
}

/**
 * Normalizes each feature (an axis, by default the last: the channels of an image) to mean 0
 * and variance 1, then scales and shifts it by trained amounts, gamma and beta. While the model
 * trains, the mean and variance are those of the batch, over every other axis, and running
 * averages of them are kept. Otherwise those averages are used, so that a sample's result does
 * not depend on the rest of its batch.
 */
export class BatchNormalization extends Layer {
    static typeName = "batchNormalization";
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis:     the axis of the features, counting the batch dimension as axis 0. Default -1.
     * - momentum: how much of the running averages each step keeps. Default 0.99.
     * - epsilon:  added to the variance, so that a feature that does not vary is not divided
     *             by zero. Default 0.001.
     * - center:   true (the default) to shift by beta
     * - scale:    true (the default) to scale by gamma
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1, momentum = 0.99, epsilon = 1e-3, center = true, scale = true } = options;
        if (!Number.isInteger(axis)) {
            throw new TypeError(`Layer "${this.name}": "axis" must be an integer.`);
        }
        if (typeof momentum !== "number" || !(momentum >= 0 && momentum <= 1)) {
            throw new TypeError(`Layer "${this.name}": "momentum" must be a number from 0 to 1.`);
        }
        if (typeof epsilon !== "number" || !(epsilon > 0) || !Number.isFinite(epsilon)) {
            throw new TypeError(`Layer "${this.name}": "epsilon" must be a positive number.`);
        }
        this.axis = axis;
        this.momentum = momentum;
        this.epsilon = epsilon;
        this.center = Boolean(center);
        this.scale = Boolean(scale);
    }

    build([inputShape]) {
        const features = inputShape[featureAxis(this, this.axis, inputShape.length + 1) - 1];
        this.gamma = this.scale ? this.addVariable("gamma", [features], { "initializer": new Ones() }) : null;
        this.beta = this.center ? this.addVariable("beta", [features], { "initializer": new Zeros() }) : null;
        this.movingMean = this.addVariable("movingMean", [features], { "trainable": false });
        this.movingVariance = this.addVariable("movingVariance", [features], { "initializer": new Ones(), "trainable": false });
    }

    call([x], ops, context) {
        const input = normalizable(ops, x);
        const { dtype } = input;
        const rank = x.shape.length;
        const along = featureAxis(this, this.axis, rank);
        // A value per feature, shaped to broadcast along the feature axis.
        const perFeature = [x.shape[along], ...new Array(rank - 1 - along).fill(1)];
        const scale = parameterOf(ops, this.gamma, 1, dtype, perFeature);
        const offset = parameterOf(ops, this.beta, 0, dtype, perFeature);
        if (context.training) {
            const others = x.shape.map((_, axis) => axis).filter((axis) => axis !== along);
            // The running averages of the statistics of the batch, updated when the step ends.
            for (const [variable, value] of [[this.movingMean, ops.reduceMean(input, others)], [this.movingVariance, ops.variance(input, others)]]) {
                const kept = ops.mul(ops.read(variable), this.momentum);
                const updated = ops.add(kept, ops.mul(ops.cast(ops.stopGradient(value), variable.dtype), 1 - this.momentum));
                ops.assign(variable, updated.dtype === variable.dtype ? updated : ops.cast(updated, variable.dtype));
            }
            return ops.normalize(input, scale, offset, others, this.epsilon);
        }
        const average = (variable) => ops.reshape(ops.cast(ops.read(variable), dtype), perFeature);
        const deviation = ops.sqrt(ops.add(average(this.movingVariance), this.epsilon));
        return ops.add(ops.mul(ops.div(ops.sub(input, average(this.movingMean)), deviation), scale), offset);
    }
}

/**
 * Normalizes each sample over its features (an axis or several, by default the last) to mean 0
 * and variance 1, then scales and shifts each feature by trained amounts, gamma and beta. It
 * does not depend on the rest of the batch, so it trains and predicts alike.
 */
export class LayerNormalization extends Layer {
    static typeName = "layerNormalization";
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis:    the axis or axes to normalize over, counting the batch dimension as axis 0.
     *            Default -1. Gamma and beta have one value per element of those axes.
     * - epsilon: added to the variance. Default 0.001.
     * - center:  true (the default) to shift by beta
     * - scale:   true (the default) to scale by gamma
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1, epsilon = 1e-3, center = true, scale = true } = options;
        const axes = Array.isArray(axis) ? axis : [axis];
        if (axes.length === 0 || !axes.every(Number.isInteger)) {
            throw new TypeError(`Layer "${this.name}": "axis" must be an integer or a non-empty array of integers.`);
        }
        if (typeof epsilon !== "number" || !(epsilon > 0) || !Number.isFinite(epsilon)) {
            throw new TypeError(`Layer "${this.name}": "epsilon" must be a positive number.`);
        }
        this.axis = Array.isArray(axis) ? [...axis] : axis;
        this.epsilon = epsilon;
        this.center = Boolean(center);
        this.scale = Boolean(scale);
    }

    // The normalized axes of an input of `rank` dimensions, in order.
    axesOf(rank) {
        const axes = (Array.isArray(this.axis) ? this.axis : [this.axis]).map((axis) => featureAxis(this, axis, rank));
        if (new Set(axes).size !== axes.length) {
            throw new RangeError(`Layer "${this.name}": "axis" names the same axis twice.`);
        }
        return axes.sort((a, b) => a - b);
    }

    build([inputShape]) {
        const shape = this.axesOf(inputShape.length + 1).map((axis) => inputShape[axis - 1]);
        this.gamma = this.scale ? this.addVariable("gamma", shape, { "initializer": new Ones() }) : null;
        this.beta = this.center ? this.addVariable("beta", shape, { "initializer": new Zeros() }) : null;
    }

    call([x], ops) {
        const input = normalizable(ops, x);
        const axes = this.axesOf(x.shape.length);
        // Gamma and beta, shaped to broadcast over the other axes.
        const kept = x.shape.slice(1).map((dimension, index) => (axes.includes(index + 1) ? dimension : 1));
        const scale = parameterOf(ops, this.gamma, 1, input.dtype, kept);
        const offset = parameterOf(ops, this.beta, 0, input.dtype, kept);
        return ops.normalize(input, scale, offset, axes, this.epsilon);
    }
}

// --- Embedding and joining --------------------------------------------------------------------

/**
 * Turns integer indices into trained vectors: index i gives row i of a table of `inputDim` rows
 * of `outputDim` numbers. An input [batch, ...] gives [batch, ..., outputDim]. Float inputs are
 * converted to int32 first. An index outside 0 to inputDim - 1 gives zeros.
 */
export class Embedding extends Layer {
    static typeName = "embedding";
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - inputDim:              the number of rows: indices go from 0 to inputDim - 1
     * - outputDim:             the length of each vector
     * - embeddingsInitializer: default RandomUniform (from -0.05 to 0.05)
     */
    constructor(options = {}) {
        super(options);
        const { inputDim, outputDim, embeddingsInitializer = new RandomUniform() } = options;
        for (const [option, value] of [["inputDim", inputDim], ["outputDim", outputDim]]) {
            if (!Number.isInteger(value) || value < 1) {
                throw new TypeError(`Layer "${this.name}": "${option}" must be a positive integer.`);
            }
        }
        if (!(embeddingsInitializer instanceof Initializer)) {
            throw new TypeError(`Layer "${this.name}": "embeddingsInitializer" must be an initializer, e.g. new gw.initializers.RandomUniform().`);
        }
        this.inputDim = inputDim;
        this.outputDim = outputDim;
        this.embeddingsInitializer = embeddingsInitializer;
    }

    build() {
        this.embeddings = this.addVariable("embeddings", [this.inputDim, this.outputDim], { "initializer": this.embeddingsInitializer });
    }

    call([x], ops) {
        const indices = getDType(x.dtype).kind === "int" ? x : ops.cast(x, "int32");
        return ops.gather(ops.read(this.embeddings), indices);
    }
}

/**
 * Joins its inputs along an axis (by default the last), counting the batch dimension as axis
 * 0, which cannot be joined. The inputs must agree on every other dimension. Inputs of
 * different dtypes are converted to one that holds them all.
 */
export class Concatenate extends Layer {
    static typeName = "concatenate";

    /**
     * @param options the layer options, and
     * - axis: default -1
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1 } = options;
        if (!Number.isInteger(axis)) {
            throw new TypeError(`Layer "${this.name}": "axis" must be an integer.`);
        }
        this.axis = axis;
    }

    call(inputs, ops) {
        if (inputs.length < 2) {
            throw new RangeError(`Layer "${this.name}" joins two or more inputs, but ${inputs.length} is connected to it.`);
        }
        const dtype = inputs.map((input) => input.dtype).reduce((a, b) => promote(a, b));
        return ops.concat(inputs.map((input) => (input.dtype === dtype ? input : ops.cast(input, dtype))), this.axis);
    }
}
