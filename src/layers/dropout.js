// Dropout: sets a random share of its input to zero while the model trains; SpatialDropout1D,
// 2D and 3D drop whole channels, and StochasticDepth whole samples (a residual branch's). The
// draws come from the randomUniform op, so every backend drops the same values.

import { inDType } from "../activations/shared.js";
import { getDType } from "../core/dtype/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { Layer } from "./layer.js";

/**
 * While the model trains, sets a share of its input to zero (`rate`) and scales the rest up by
 * 1 / (1 - rate), so that sums keep their expected size. Otherwise it passes its input through.
 * Which values it drops follows the seed, the layer (its name if it was given one, its position
 * in the model otherwise), the training step and the position of each value: the same on every
 * backend, and again after a checkpoint is resumed.
 */
export class Dropout extends Layer {
    static typeName = "dropout";
    static stepwise = true;
    static className = "Dropout";
    static options = ["rate", "seed"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - rate: the share of values set to zero, from 0 up to, but not including, 1
     * - seed: default 0
     */
    constructor(options = {}) {
        super(options);
        const { rate, seed = 0 } = options;
        this.rate = requireRate(this, rate);
        this.seed = requireSeed(seed, `Layer "${this.name}": "seed"`);
    }

    call([x], ops, context) {
        if (!context.training || this.rate === 0) {
            return x;
        }
        requireFloats(this, x, "drops");
        return dropValues(ops, context, x, this.rate, this.seed);
    }
}

/** Checks a layer's `rate` option: a number from 0 up to, but not including, 1. */
export function requireRate(layer, rate) {
    if (typeof rate !== "number" || !(rate >= 0 && rate < 1)) {
        throw new TypeError(`Layer "${layer.name}": "rate" must be a number from 0 up to, but not including, 1.`);
    }
    return rate;
}

/** Checks that a layer that changes values while training (`verb` them) gets floats. */
export function requireFloats(layer, x, verb) {
    if (getDType(x.dtype).kind !== "float") {
        throw new TypeError(`Layer "${layer.name}" ${verb} float values, but its input is ${x.dtype}.`);
    }
}

// SpatialDropout1D, 2D and 3D: Dropout of whole channels, for inputs of `rank` dimensions with the
// batch: one draw per sample and channel, the same at every position.
function spatialDropout(rank, typeName, className) {
    return class extends Dropout {
        static typeName = typeName;
        static className = className;
        static options = [];
        static inputCount = 1;

        call([x], ops, context) {
            if (!context.training || this.rate === 0) {
                return x;
            }
            if (x.shape.length !== rank || !isBatch(x.shape[0])) {
                throw new RangeError(`Layer "${this.name}" takes inputs of ${rank} dimensions with the batch first ([batch, ..., channels]), but got ${formatShape(x.shape)}.`);
            }
            requireFloats(this, x, "drops");
            const perChannel = [x.shape[0], ...new Array(rank - 2).fill(1), x.shape.at(-1)];
            return dropValues(ops, context, x, this.rate, this.seed, perChannel);
        }
    };
}

/**
 * Dropout of whole channels while the model trains: a channel of a sample is dropped at every
 * position, or kept at every one, as Keras's SpatialDropout. Neighbouring values of a sequence or
 * an image are alike, so dropping single ones would hide little. For sequences
 * [batch, steps, channels]; SpatialDropout2D for images and SpatialDropout3D for volumes.
 */
export const SpatialDropout1D = spatialDropout(3, "spatialDropout1d", "SpatialDropout1D");
export const SpatialDropout2D = spatialDropout(4, "spatialDropout2d", "SpatialDropout2D");
export const SpatialDropout3D = spatialDropout(5, "spatialDropout3d", "SpatialDropout3D");

/**
 * Stochastic depth (Huang et al. 2016), as torchvision's StochasticDepth: while the model trains,
 * drops its whole input with probability `rate`, of each sample apart ("row", the default) or of
 * the whole batch at once ("batch"), and scales what it keeps by 1 / (1 - rate). It goes on a
 * residual branch, before the sum, so that a dropped branch leaves the sum its shortcut: the
 * network is shallower for that sample and step. Otherwise it passes its input through. Its draws
 * follow the seed, the layer and the step, as Dropout's: the same on every backend, not PyTorch's.
 */
export class StochasticDepth extends Dropout {
    static typeName = "stochasticDepth";
    static className = "StochasticDepth";
    static options = ["mode"];
    static inputCount = 1;

    /**
     * @param options Dropout's options (rate, seed), and
     * - mode: "row" (the default), a draw per sample; or "batch", one for the whole batch
     */
    constructor(options = {}) {
        super(options);
        const { mode = "row" } = options;
        if (mode !== "row" && mode !== "batch") {
            throw new TypeError(`Layer "${this.name}": "mode" must be "row" or "batch", but it is ${JSON.stringify(mode)}.`);
        }
        this.mode = mode;
    }

    call([x], ops, context) {
        if (!context.training || this.rate === 0) {
            return x;
        }
        if (!isBatch(x.shape[0])) {
            throw new RangeError(`Layer "${this.name}" takes inputs with the batch dimension first, but got ${formatShape(x.shape)}.`);
        }
        requireFloats(this, x, "drops");
        const ones = new Array(x.shape.length - 1).fill(1);
        return dropValues(ops, context, x, this.rate, this.seed, this.mode === "row" ? [x.shape[0], ...ones] : [1, ...ones]);
    }
}

/**
 * x with a share `rate` of its values set to zero and the rest scaled up by 1 / (1 - rate), with
 * one draw of the layer's random numbers (context.randomUniform) of `shape`, which broadcasts to
 * x's (by default x's own). For layers that drop values in their training pass: Dropout,
 * SpatialDropout, and the attention weights of the attention layers.
 */
export function dropValues(ops, context, x, rate, seed, shape = x.shape) {
    // A value is dropped where its draw, uniform in [0, 1), is below the rate.
    const draws = context.randomUniform(shape, { seed });
    const dropped = ops.select(ops.greater(rate, draws), 0, ops.mul(x, 1 / (1 - rate)));
    // A packed float is scaled in float32; the result keeps the input's dtype.
    return inDType(ops, dropped, x.dtype);
}
