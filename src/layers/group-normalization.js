// GroupNormalization: the channels split into groups, each group of each sample normalized on
// its own (Wu and He, 2018). A reshape gives the groups an axis of their own, then the normalize
// op works over the other axes but the batch.

import { BATCH } from "../core/graph/batch.js";
import { formatShape } from "../core/graph/shape.js";
import { Ones, Zeros } from "../initializers/index.js";
import { Layer } from "./layer.js";
import { featureAxis, normalizable, parameterOf } from "./normalization.js";

/**
 * Splits the channels (an axis, by default the last) into `groups` and normalizes each group of
 * each sample to mean 0 and variance 1, over its channels and every other axis but the batch;
 * then scales and shifts each channel by trained amounts, gamma and beta. It does not depend on
 * the rest of the batch, so it trains and predicts alike. One group is LayerNormalization over a
 * whole sample; as many groups as channels is instance normalization.
 */
export class GroupNormalization extends Layer {
    static typeName = "groupNormalization";
    static className = "GroupNormalization";
    static options = ["groups", "axis", "epsilon", "center", "scale"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - groups:  how many groups; it must divide the number of channels. Default 32.
     * - axis:    the axis of the channels, counting the batch dimension as axis 0. Default -1.
     * - epsilon: added to the variance. Default 0.001.
     * - center:  true (the default) to shift by beta
     * - scale:   true (the default) to scale by gamma
     */
    constructor(options = {}) {
        super(options);
        const { groups = 32, axis = -1, epsilon = 1e-3, center = true, scale = true } = options;
        if (!Number.isInteger(groups) || groups < 1) {
            throw new TypeError(`Layer "${this.name}": "groups" must be a positive integer.`);
        }
        if (!Number.isInteger(axis)) {
            throw new TypeError(`Layer "${this.name}": "axis" must be an integer.`);
        }
        if (typeof epsilon !== "number" || !(epsilon > 0) || !Number.isFinite(epsilon)) {
            throw new TypeError(`Layer "${this.name}": "epsilon" must be a positive number.`);
        }
        this.groups = groups;
        this.axis = axis;
        this.epsilon = epsilon;
        this.center = Boolean(center);
        this.scale = Boolean(scale);
    }

    // The axis of the channels in an input of `rank` dimensions, and their number, which the
    // groups must divide.
    channelsOf(shape) {
        const along = featureAxis(this, this.axis, shape.length);
        const channels = shape[along];
        if (channels % this.groups !== 0) {
            throw new RangeError(`Layer "${this.name}" splits ${channels} channels into ${this.groups} groups, which does not divide them (input ${formatShape(shape)}).`);
        }
        return { along, channels };
    }

    build([inputShape]) {
        const { channels } = this.channelsOf([BATCH, ...inputShape]);
        this.gamma = this.scale ? this.addVariable("gamma", [channels], { "initializer": new Ones() }) : null;
        this.beta = this.center ? this.addVariable("beta", [channels], { "initializer": new Zeros() }) : null;
    }

    call([x], ops) {
        const input = normalizable(ops, x);
        const { along, channels } = this.channelsOf(x.shape);
        const size = channels / this.groups;
        // [batch, ..., groups, size, ...]: the group of each channel gets an axis of its own.
        const grouped = [...x.shape.slice(0, along), this.groups, size, ...x.shape.slice(along + 1)];
        const axes = grouped.map((_, axis) => axis).filter((axis) => axis !== 0 && axis !== along);
        // Gamma and beta per channel, shaped to broadcast over the other axes.
        const perChannel = [this.groups, size, ...new Array(x.shape.length - 1 - along).fill(1)];
        const scale = parameterOf(ops, this.gamma, 1, input.dtype, perChannel);
        const offset = parameterOf(ops, this.beta, 0, input.dtype, perChannel);
        const normalized = ops.normalize(ops.reshape(input, grouped), scale, offset, axes, this.epsilon);
        return ops.reshape(normalized, x.shape);
    }
}
