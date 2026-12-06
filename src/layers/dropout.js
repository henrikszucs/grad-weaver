// Dropout: sets a random share of its input to zero while the model trains. The draws come
// from the randomUniform op, so every backend drops the same values.

import { getDType } from "../core/dtype/index.js";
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
        return dropValues(ops, context, x, this.rate, this.seed);
    }
}

/**
 * x with a share `rate` of its values set to zero and the rest scaled up by 1 / (1 - rate), with
 * one draw of the layer's random numbers (context.randomUniform). For layers that drop values in
 * their training pass: Dropout, and the attention weights of MultiHeadAttention.
 */
export function dropValues(ops, context, x, rate, seed) {
    // A value is dropped where its draw, uniform in [0, 1), is below the rate.
    const draws = context.randomUniform(x.shape, { seed });
    const dropped = ops.select(ops.greater(rate, draws), 0, ops.mul(x, 1 / (1 - rate)));
    // A packed float is scaled in float32; the result keeps the input's dtype.
    return dropped.dtype === x.dtype ? dropped : ops.cast(dropped, x.dtype);
}
