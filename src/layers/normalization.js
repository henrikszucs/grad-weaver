// The normalization layers, BatchNormalization and LayerNormalization, and the helpers they
// share with GroupNormalization (group-normalization.js) and the normalizations by a length
// (norms.js). Both normalize with the normalize op, which takes a native float, so other inputs
// are cast to float32 first.

import { getDType } from "../core/dtype/index.js";
import { normalizeAxis } from "../core/graph/shape.js";
import { Ones, Zeros } from "../initializers/index.js";
import { Layer, layerState } from "./layer.js";

// The axis of a normalization layer, given over the whole input with the batch dimension first
// (as in Keras: -1 is the last axis), as an axis of an input of `rank` dimensions.
export function featureAxis(layer, axis, rank) {
    const along = normalizeAxis(axis, rank);
    if (along === 0) {
        throw new RangeError(`Layer "${layer.name}": "axis" cannot be the batch dimension.`);
    }
    return along;
}

// What a normalization layer calculates on: its input in a native float (float16, float32 or
// float64), which the normalize op needs; integers and narrow floats become float32.
export function normalizable(ops, x) {
    const { kind, packed } = getDType(x.dtype);
    return kind === "float" && !packed ? x : ops.cast(x, "float32");
}

// A variable of a normalization layer in the dtype it calculates in, or a constant if the layer
// has none (center or scale turned off). `shape` makes it broadcast along the right axes.
export function parameterOf(ops, variable, fallback, dtype, shape) {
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
 *
 * A frozen layer (`trainable: false`) uses its averages in the training pass too and never
 * updates them, as Keras does: a pretrained part of a model stays what it was. A layer that is
 * not frozen cannot be shared (share()): each of its nodes would update the same averages, and
 * a variable is assigned once in a step.
 */
export class BatchNormalization extends Layer {
    static typeName = "batchNormalization";
    static className = "BatchNormalization";
    static options = ["axis", "momentum", "epsilon", "center", "scale"];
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
        // A frozen layer keeps its averages: it normalizes with them in both passes.
        if (context.training && this.trainable) {
            if (layerState(this).original !== this) {
                throw new TypeError(`Layer "${this.name}" shares the BatchNormalization layer "${layerState(this).original.name}" (share()), which cannot be shared while it trains: each of its nodes would update the same running averages. Use a layer of its own for each place, or freeze the layer ("trainable": false), which then normalizes with its averages.`);
            }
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
    static className = "LayerNormalization";
    static options = ["axis", "epsilon", "center", "scale"];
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
