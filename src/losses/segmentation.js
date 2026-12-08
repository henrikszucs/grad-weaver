// The losses of overlap, for segmentation, as Keras's: how much of the target an output covers
// and how little beyond it (Dice), with false positives and false negatives weighed apart
// (Tversky). Each is over a sample's positions, one value per sample, where Keras's default takes
// the whole batch at once; both take probabilities (a sigmoid's or a softmax's) and targets of 0
// and 1, or any values from 0 to 1.

import { EPSILON, inFloats, Loss, requireNonNegative } from "./loss.js";

// The sum over every axis but the batch: one value per sample.
function sampleSum(values, ops) {
    const axes = values.shape.slice(1).map((_, index) => index + 1);
    return axes.length > 0 ? ops.reduceSum(values, axes) : values;
}

/**
 * The Dice loss: 1 - 2 Σ y ŷ / (Σ y + Σ ŷ + 1e-7) over a sample's positions, 0 where the output
 * is the target and 1 where they have nothing in common. Unlike the mean over positions of other
 * losses, a small object weighs as much as the background around it.
 */
export class Dice extends Loss {
    static typeName = "dice";
    static className = "Dice";
    static options = [];

    call(yTrue, yPred, ops) {
        const targets = inFloats(yTrue, ops);
        const outputs = inFloats(yPred, ops);
        const overlap = sampleSum(ops.mul(targets, outputs), ops);
        const total = ops.add(ops.add(sampleSum(targets, ops), sampleSum(outputs, ops)), EPSILON);
        return ops.sub(1, ops.div(ops.mul(overlap, 2), total));
    }
}

/**
 * The Tversky loss: 1 - TP / (TP + α FP + β FN + 1e-7) over a sample's positions, with
 * TP = Σ y ŷ, FP = Σ (1 - y) ŷ and FN = Σ y (1 - ŷ). With α = β = 0.5 it is the Dice loss; a
 * larger β weighs a missed part of the target more than an output beyond it (for small objects,
 * say).
 */
export class Tversky extends Loss {
    static typeName = "tversky";
    static className = "Tversky";
    static options = ["alpha", "beta"];

    /**
     * @param options the loss options, and
     * - alpha: the weight of false positives, a number of 0 or more. Default 0.5.
     * - beta: the weight of false negatives, a number of 0 or more. Default 0.5.
     */
    constructor(options = {}) {
        super(options);
        this.alpha = requireNonNegative(this, "alpha", options.alpha ?? 0.5);
        this.beta = requireNonNegative(this, "beta", options.beta ?? 0.5);
    }

    call(yTrue, yPred, ops) {
        const targets = inFloats(yTrue, ops);
        const outputs = inFloats(yPred, ops);
        const truePositives = sampleSum(ops.mul(outputs, targets), ops);
        const falsePositives = sampleSum(ops.mul(ops.sub(1, targets), outputs), ops);
        const falseNegatives = sampleSum(ops.mul(targets, ops.sub(1, outputs)), ops);
        const total = ops.add(ops.add(ops.add(truePositives, ops.mul(falsePositives, this.alpha)), ops.mul(falseNegatives, this.beta)), EPSILON);
        return ops.sub(1, ops.div(truePositives, total));
    }
}
