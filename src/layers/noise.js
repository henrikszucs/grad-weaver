// The noise layers, which change values only while the model trains: GaussianNoise (adds normal
// noise), GaussianDropout (multiplies by normal noise around 1) and AlphaDropout (dropout that
// keeps the mean and variance of SELU's outputs). Their draws come from the randomUniform op,
// so every backend draws the same numbers.

import { requireSeed } from "../core/random.js";
import { requireFloats, requireRate } from "./dropout.js";
import { Layer } from "./layer.js";

/**
 * Normally distributed numbers (mean 0, variance 1) of `shape`, from two draws of uniform ones
 * (Box–Muller): sqrt(−2 log(1 − u)) · cos(2π v). 1 − u is above 0, so the log is finite.
 */
function normalDraws(ops, context, shape, seed) {
    const radius = ops.sqrt(ops.mul(ops.log(ops.sub(1, context.randomUniform(shape, { seed }))), -2));
    return ops.mul(radius, ops.cos(ops.mul(context.randomUniform(shape, { seed }), 2 * Math.PI)));
}

// A result in x's dtype: a packed float is calculated in float32.
const inDType = (ops, x, value) => (value.dtype === x.dtype ? value : ops.cast(value, x.dtype));

/** Adds normal noise of deviation `stddev` to every value while the model trains. */
export class GaussianNoise extends Layer {
    static typeName = "gaussianNoise";
    static className = "GaussianNoise";
    static options = ["stddev", "seed"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - stddev: the standard deviation of the noise, from 0 up
     * - seed:   default 0
     */
    constructor(options = {}) {
        super(options);
        const { stddev, seed = 0 } = options;
        if (typeof stddev !== "number" || !(stddev >= 0) || !Number.isFinite(stddev)) {
            throw new TypeError(`Layer "${this.name}": "stddev" must be a number from 0 up.`);
        }
        this.stddev = stddev;
        this.seed = requireSeed(seed, `Layer "${this.name}": "seed"`);
    }

    call([x], ops, context) {
        if (!context.training || this.stddev === 0) {
            return x;
        }
        requireFloats(this, x, "adds noise to");
        return inDType(ops, x, ops.add(x, ops.mul(normalDraws(ops, context, x.shape, this.seed), this.stddev)));
    }
}

/**
 * Multiplies every value by normal noise of mean 1 and deviation sqrt(rate / (1 − rate)) while
 * the model trains: a smooth dropout, with the variance that Dropout of the same rate gives.
 */
export class GaussianDropout extends Layer {
    static typeName = "gaussianDropout";
    static className = "GaussianDropout";
    static options = ["rate", "seed"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - rate: from 0 up to, but not including, 1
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
        requireFloats(this, x, "multiplies noise into");
        const deviation = Math.sqrt(this.rate / (1 - this.rate));
        const noise = ops.add(ops.mul(normalDraws(ops, context, x.shape, this.seed), deviation), 1);
        return inDType(ops, x, ops.mul(x, noise));
    }
}

// SELU's constants (Klambauer et al., 2017): a dropped value becomes SELU's smallest output,
// −alpha · scale.
const SELU_ALPHA = 1.6732632423543772;
const SELU_SCALE = 1.0507009873554805;

/**
 * Dropout for networks of SELU activations, as Keras's AlphaDropout: while the model trains, a
 * share `rate` of the values becomes SELU's smallest output rather than 0, and an affine map then
 * restores the mean and variance that SELU keeps.
 */
export class AlphaDropout extends Layer {
    static typeName = "alphaDropout";
    static className = "AlphaDropout";
    static options = ["rate", "seed"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - rate: from 0 up to, but not including, 1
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
        const dropped = -SELU_ALPHA * SELU_SCALE;
        const a = ((1 - this.rate) * (1 + this.rate * dropped ** 2)) ** -0.5;
        const b = -a * dropped * this.rate;
        // A value is kept where its draw is at least the rate, as in Keras.
        const kept = ops.greaterEqual(context.randomUniform(x.shape, { "seed": this.seed }), this.rate);
        return inDType(ops, x, ops.add(ops.mul(ops.select(kept, x, dropped), a), b));
    }
}
