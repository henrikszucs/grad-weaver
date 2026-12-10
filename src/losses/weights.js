// The losses that weigh their positions by the true class, for unbalanced data: the base classes
// of those that pick one class out of several, given one-hot (OneHotLoss) or as its number
// (ClassNumberLoss), with `classWeights`, and of those of yes-or-no answers (YesNoLoss), with
// `positiveWeight`. A position's loss is multiplied by the weight of its true class, and the
// weights are also what the mean over a batch divides by (Loss.weightOf()), unless `divideBy` says
// otherwise. Weights follow from the targets alone, and are calculated in float32.

import { inDType } from "../activations/shared.js";
import { classNumbersOf, ignoreClassOf, ofNamedClass, withoutIgnored } from "./classes.js";
import { Loss, perSample, requirePositive } from "./loss.js";

// The weights as a constant, [classes].
const constantOf = (ops, weights) => ops.constant(Float32Array.from(weights), [weights.length], "float32");

// The base of the three: a subclass gives its positions' weights, weightsOf().
class WeightedLoss extends Loss {
    // The weight of every position, [batch, ...] in float32, or null where none has one.
    weightsOf(yTrue, ops) {
        return null;
    }

    weightOf(yTrue, ops) {
        const weights = this.weightsOf(yTrue, ops);
        return weights === null ? null : perSample(weights, ops);
    }

    // The losses of positions [batch, ...], each times its weight, as one value per sample.
    weighted(losses, yTrue, ops) {
        const weights = this.weightsOf(yTrue, ops);
        return perSample(weights === null ? losses : ops.mul(losses, weights), ops);
    }
}

// The option classWeights, and the check that it fits the output.
class ClassWeightedLoss extends WeightedLoss {
    static options = ["classWeights"];

    /**
     * @param options the loss options, and
     * - classWeights: an array with a number of 0 or more for each class, not all 0: what a
     *                 position of that class counts. Default: none, every position alike.
     */
    constructor(options = {}) {
        super(options);
        const { classWeights = null } = options;
        const isWeight = (weight) => typeof weight === "number" && weight >= 0 && Number.isFinite(Math.fround(weight));
        if (classWeights !== null && !(Array.isArray(classWeights) && classWeights.every(isWeight) && classWeights.some((weight) => Math.fround(weight) > 0))) {
            throw new TypeError(`Loss "${this.name}": "classWeights" must be an array with a number of 0 or more for each class, not all 0.`);
        }
        this.classWeights = classWeights === null ? null : Object.freeze([...classWeights]);
    }

    targetOf(output) {
        const format = super.targetOf(output);
        if (this.classWeights !== null && output.shape.length > 1 && output.shape.at(-1) !== this.classWeights.length) {
            throw new RangeError(`Loss "${this.name}": "classWeights" has ${this.classWeights.length} weights, but the output has ${output.shape.at(-1)} classes.`);
        }
        return format;
    }
}

/**
 * The base of the losses whose targets have the output's shape [batch, ..., classes]. A position
 * weighs the sum of each class's target times its weight: the true class's weight, if it is one-hot.
 */
export class OneHotLoss extends ClassWeightedLoss {
    static options = [];

    weightsOf(yTrue, ops) {
        return this.classWeights === null ? null : ops.reduceSum(ops.mul(inDType(ops, yTrue, "float32"), constantOf(ops, this.classWeights)), [-1]);
    }
}

/**
 * The base of the losses whose targets are class numbers, int32 [batch, ...]. A position whose
 * number names no class weighs 0, and so does one of `ignoreClass`.
 */
export class ClassNumberLoss extends ClassWeightedLoss {
    static options = ["ignoreClass"];

    /**
     * @param options the options of ClassWeightedLoss, and
     * - ignoreClass: a class number whose positions do not count (padding). Default: none.
     */
    constructor(options = {}) {
        super(options);
        this.ignoreClass = ignoreClassOf(options, `Loss "${this.name}"`);
    }

    targetOf(output) {
        const format = classNumbersOf(output, `Loss "${this.name}"`);
        super.targetOf(output);
        return format;
    }

    weightsOf(yTrue, ops) {
        return this.classWeights === null ? null : withoutIgnored(ops, ofNamedClass(ops, yTrue, constantOf(ops, this.classWeights)), yTrue, this.ignoreClass);
    }
}

/** The base of the losses of yes-or-no answers, with targets from 0 (no) to 1 (yes). */
export class YesNoLoss extends WeightedLoss {
    static options = ["positiveWeight"];

    /**
     * @param options the loss options, and
     * - positiveWeight: what a yes counts, a positive number, where a no counts 1. Default 1.
     */
    constructor(options = {}) {
        super(options);
        this.positiveWeight = requirePositive(this, "positiveWeight", options.positiveWeight ?? 1);
    }

    // y positiveWeight + (1 - y), which is exact for targets of 0 and 1.
    weightsOf(yTrue, ops) {
        if (this.positiveWeight === 1) {
            return null;
        }
        const yes = inDType(ops, yTrue, "float32");
        return ops.add(ops.mul(yes, this.positiveWeight), ops.sub(1, yes));
    }
}
