// The regression losses, as Keras's: of the differences between outputs and targets
// (MeanSquaredError, MeanAbsoluteError, Huber, LogCosh), of their logarithms or ratios
// (MeanSquaredLogarithmicError, MeanAbsolutePercentageError), of the angle between them
// (CosineSimilarity), and of counts (Poisson). Each gives the mean over a sample's positions.

import { EPSILON, inFloats, inWideFloats, Loss, perSample, requirePositive } from "./loss.js";

// The difference of the output and its targets, in floats.
const differenceOf = (yTrue, yPred, ops) => ops.sub(inFloats(yPred, ops), inFloats(yTrue, ops));

// The mean of the squared differences over all values of a sample.
export class MeanSquaredError extends Loss {
    static typeName = "meanSquaredError";
    static className = "MeanSquaredError";
    static options = [];

    call(yTrue, yPred, ops) {
        const difference = differenceOf(yTrue, yPred, ops);
        return perSample(ops.mul(difference, difference), ops);
    }
}

// The mean of the absolute differences: less moved by a few large errors than the squared.
export class MeanAbsoluteError extends Loss {
    static typeName = "meanAbsoluteError";
    static className = "MeanAbsoluteError";
    static options = [];

    call(yTrue, yPred, ops) {
        return perSample(ops.abs(differenceOf(yTrue, yPred, ops)), ops);
    }
}

/**
 * Huber's loss: half the squared difference x where |x| <= delta, and delta * |x| - delta² / 2
 * beyond, where it grows as the absolute difference does. Squared errors near the targets,
 * absolute ones far from them.
 */
export class Huber extends Loss {
    static typeName = "huber";
    static className = "Huber";
    static options = ["delta"];

    /**
     * @param options the loss options, and
     * - delta: where the loss turns from squared to absolute, a positive number. Default 1.
     */
    constructor(options = {}) {
        super(options);
        this.delta = requirePositive(this, "delta", options.delta ?? 1);
    }

    call(yTrue, yPred, ops) {
        const { delta } = this;
        const difference = differenceOf(yTrue, yPred, ops);
        const size = ops.abs(difference);
        const near = ops.mul(ops.mul(difference, difference), 0.5);
        const far = ops.sub(ops.mul(size, delta), 0.5 * delta * delta);
        return perSample(ops.select(ops.lessEqual(size, delta), near, far), ops);
    }
}

/**
 * The logarithm of the hyperbolic cosine of the difference x: about x² / 2 near the targets and
 * |x| - log 2 far from them, as Huber's with a smooth turn. Calculated as x + softplus(-2x) -
 * log 2, which cannot overflow.
 */
export class LogCosh extends Loss {
    static typeName = "logCosh";
    static className = "LogCosh";
    static options = [];

    call(yTrue, yPred, ops) {
        const difference = differenceOf(yTrue, yPred, ops);
        return perSample(ops.sub(ops.add(difference, ops.softplus(ops.mul(difference, -2))), Math.LN2), ops);
    }
}

/**
 * The mean squared difference of log(1 + value), of outputs and targets that are not negative:
 * relative errors, for values that span orders of magnitude. Values below 1e-7 count as 1e-7, as
 * in Keras.
 */
export class MeanSquaredLogarithmicError extends Loss {
    static typeName = "meanSquaredLogarithmicError";
    static className = "MeanSquaredLogarithmicError";
    static options = [];

    call(yTrue, yPred, ops) {
        const logOf = (value) => ops.log1p(ops.maximum(inFloats(value, ops), EPSILON));
        const difference = ops.sub(logOf(yPred), logOf(yTrue));
        return perSample(ops.mul(difference, difference), ops);
    }
}

/**
 * The mean absolute difference as a percentage of the target: 100 * |y - ŷ| / |y|, with |y| at
 * least 1e-7, as in Keras.
 */
export class MeanAbsolutePercentageError extends Loss {
    static typeName = "meanAbsolutePercentageError";
    static className = "MeanAbsolutePercentageError";
    static options = [];

    call(yTrue, yPred, ops) {
        const targets = inFloats(yTrue, ops);
        const share = ops.abs(ops.div(ops.sub(targets, inFloats(yPred, ops)), ops.maximum(ops.abs(targets), EPSILON)));
        return ops.mul(perSample(share, ops), 100);
    }
}

/**
 * Minus the cosine of the angle between output and target along an axis: -1 where they point the
 * same way, 0 where they are orthogonal, 1 where they are opposite. Each is divided by its norm,
 * at least 1e-7 (as Keras's normalize()), so that a zero vector gives 0. An output with more axes
 * gives the mean over its other positions.
 */
export class CosineSimilarity extends Loss {
    static typeName = "cosineSimilarity";
    static className = "CosineSimilarity";
    static options = ["axis"];

    /**
     * @param options the loss options, and
     * - axis: the axis of the vectors, counting the batch dimension as 0, or from the end if
     *         negative; not the batch dimension. Default -1, the last.
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1 } = options;
        if (!Number.isInteger(axis) || axis === 0) {
            throw new TypeError(`Loss "${this.name}": "axis" must be an integer other than 0, the batch dimension.`);
        }
        this.axis = axis;
    }

    call(yTrue, yPred, ops) {
        const rank = yPred.shape.length;
        const axis = this.axis < 0 ? this.axis + rank : this.axis;
        if (axis < 1 || axis >= rank) {
            throw new RangeError(`Loss "${this.name}": "axis" is ${this.axis}, which an output of shape [${yPred.shape.join(", ")}] does not have beside the batch dimension.`);
        }
        // In float32 at least: the smallest norm's square, 1e-14, is 0 in float16.
        const unit = (value) => {
            const floats = inWideFloats(value, ops);
            const squares = ops.reduceSum(ops.mul(floats, floats), [axis], true);
            return ops.mul(floats, ops.rsqrt(ops.maximum(squares, EPSILON * EPSILON)));
        };
        return perSample(ops.neg(ops.reduceSum(ops.mul(unit(yTrue), unit(yPred)), [axis])), ops);
    }
}

/**
 * The negative log-likelihood of counts y under Poisson distributions whose rates the output
 * gives as logarithms s: exp(s) - y * s, without the term of y alone. Log rates, as PyTorch's
 * PoissonNLLLoss takes by default, so that a rate is never negative and its log never taken of 0;
 * Keras's Poisson takes the rates themselves.
 */
export class Poisson extends Loss {
    static typeName = "poisson";
    static className = "Poisson";
    static options = [];

    call(yTrue, yPred, ops) {
        const logRates = inFloats(yPred, ops);
        return perSample(ops.sub(ops.exp(logRates), ops.mul(inFloats(yTrue, ops), logRates)), ops);
    }
}
