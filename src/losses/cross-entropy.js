// The cross-entropies: of scores for one class out of several, with the true class given as
// probabilities (SoftmaxCrossEntropy) or as its number (SparseSoftmaxCrossEntropy), and of scores
// for yes-or-no answers (BinaryCrossEntropy), each with Keras's label smoothing; and the KL
// divergence, the cross-entropy less the targets' own entropy. Each takes scores, with no
// activation, so that it cannot overflow or take the log of 0.

import { ofNamedClass, requireClassAxis, withoutIgnored } from "./classes.js";
import { inFloats, Loss, perSample, requireFraction } from "./loss.js";
import { ClassNumberLoss, OneHotLoss, YesNoLoss } from "./weights.js";

// The labelSmoothing option: from 0 to 1, default 0.
export const labelSmoothingOf = (loss, options) => requireFraction(loss, "labelSmoothing", options.labelSmoothing ?? 0);

// Targets in floats, smoothed as Keras smooths them: y (1 - α) + α / classes, which takes α from
// the true class and shares it among all; the targets as they are where α is 0.
export function smoothed(targets, smoothing, classes, ops) {
    const floats = inFloats(targets, ops);
    return smoothing === 0 ? floats : ops.add(ops.mul(floats, 1 - smoothing), smoothing / classes);
}

// The losses of classes from the scores themselves and their logSumExp, whose kernels read the
// scores without writing them out: -log p of a class is logSumExp(x) - x of it. Of targets t that
// add up over the classes, logSumExp(x) * sum(t) - sum(t * x); of one class each, logSumExp(x) - x
// of it, the same for one-hot targets, bit for bit. Their gradient, softmax(x) * sum(t) - t, is
// then element-wise, one pass over the scores; made of log-probabilities (x - logSumExp(x), or
// logSoftmax), the backward pass summed them again, and the forward pass wrote exp(x - lse) for it
// (GPT-2's loss, 4096 rows of 50,257 scores: 11 ms of a step on "vulkan" with logSoftmax).
const classLoss = (ops, scores, picked, weight) => ops.sub(ops.mul(ops.logSumExp(scores, [-1]), weight), picked);

// The cross-entropy of scores s for yes-or-no targets y: -(y log p + (1 - y) log(1 - p)) for
// p = sigmoid(s), as relu(s) - s y + log(1 + exp(-|s|)), in which no exp() can overflow.
export function sigmoidCrossEntropy(scores, targets, ops) {
    return ops.add(ops.sub(ops.relu(scores), ops.mul(scores, targets)), ops.log(ops.add(ops.exp(ops.neg(ops.abs(scores))), 1)));
}

/**
 * Cross-entropy for picking one class out of several. The output gives a score per class along
 * its last axis, with no activation: softmax turns the scores into probabilities. The targets
 * are the true class one-hot ([0, 1, 0]), or probabilities that add up to 1. The loss is
 * -log(the probability of the true class), calculated with log-softmax, which cannot overflow
 * or take the log of 0. An output with more axes than [batch, classes] (a class per pixel, say)
 * gives the mean over its positions.
 */
export class SoftmaxCrossEntropy extends OneHotLoss {
    static typeName = "softmaxCrossEntropy";
    static className = "SoftmaxCrossEntropy";
    static options = ["labelSmoothing"];

    /**
     * @param options those of OneHotLoss (weights.js), and
     * - labelSmoothing: from 0 to 1, the share of the true class's probability given to all
     *                   classes alike, as Keras's: targets y become y (1 - α) + α / classes.
     *                   Default 0.
     */
    constructor(options = {}) {
        super(options);
        this.labelSmoothing = labelSmoothingOf(this, options);
    }

    call(yTrue, yPred, ops) {
        requireClassAxis(yPred, `Loss "${this.name}"`);
        const targets = smoothed(yTrue, this.labelSmoothing, yPred.shape.at(-1), ops);
        return this.weighted(classLoss(ops, yPred, ops.reduceSum(ops.mul(targets, yPred), [-1]), ops.reduceSum(targets, [-1])), yTrue, ops);
    }
}

/**
 * Cross-entropy for picking one class out of several, as SoftmaxCrossEntropy, with the true class
 * given as its number: an output of scores [batch, ..., classes] has targets [batch, ...] of
 * int32, which take far less memory than one-hot ones for many classes (a word of a large
 * vocabulary). A class number outside 0 to classes - 1 names no class, as targets of all 0s: a
 * loss of 0, or with label smoothing only the smoothing's share. With `ignoreClass`, the
 * positions of that class count as 0: padding, say. The mean of a sample is over all its
 * positions, those included; with `classWeights`, both kinds of position weigh 0. Without label
 * smoothing, the loss of one-hot targets of the same classes is SoftmaxCrossEntropy's, bit for bit.
 */
export class SparseSoftmaxCrossEntropy extends ClassNumberLoss {
    static typeName = "sparseSoftmaxCrossEntropy";
    static className = "SparseSoftmaxCrossEntropy";
    static options = ["labelSmoothing"];

    /**
     * @param options those of ClassNumberLoss (weights.js), and
     * - labelSmoothing: from 0 to 1, as SoftmaxCrossEntropy's. Default 0.
     */
    constructor(options = {}) {
        super(options);
        this.labelSmoothing = labelSmoothingOf(this, options);
    }

    call(yTrue, yPred, ops) {
        // -log p of the named class: the scores' logSumExp less its score, the score with every other
        // class's set to 0, added up; 0 where no class is named (as targets of all 0s).
        const classes = yPred.shape.at(-1);
        const names = ops.logicalAnd(ops.greaterEqual(yTrue, 0), ops.less(yTrue, classes));
        const named = ops.select(names, classLoss(ops, yPred, ofNamedClass(ops, yTrue, yPred), 1), 0);
        // Smoothed one-hot targets, without making them: 1 - α of the named class's term and α of
        // the mean of every class's, logSumExp(x) - mean(x).
        const { labelSmoothing } = this;
        const loss = labelSmoothing === 0
            ? named
            : ops.add(ops.mul(named, 1 - labelSmoothing), ops.mul(ops.sub(ops.logSumExp(yPred, [-1]), ops.reduceMean(yPred, [-1])), labelSmoothing));
        return this.weighted(withoutIgnored(ops, loss, yTrue, this.ignoreClass), yTrue, ops);
    }
}

/**
 * Cross-entropy for yes-or-no answers. Each value of the output is a score, with no activation:
 * above 0 means yes, and the sigmoid turns it into the probability of yes. The targets are 1
 * for yes and 0 for no, or probabilities. Calculated as relu(s) - s * y + log(1 + exp(-|s|)),
 * which is -(y log p + (1 - y) log(1 - p)) for p = sigmoid(s), written so that no exp() can
 * overflow whatever the score. Several values per sample (independent answers) give their mean.
 */
export class BinaryCrossEntropy extends YesNoLoss {
    static typeName = "binaryCrossEntropy";
    static className = "BinaryCrossEntropy";
    static options = ["labelSmoothing"];

    /**
     * @param options those of YesNoLoss (weights.js), and
     * - labelSmoothing: from 0 to 1, as Keras's: targets y become y (1 - α) + α / 2. Default 0.
     */
    constructor(options = {}) {
        super(options);
        this.labelSmoothing = labelSmoothingOf(this, options);
    }

    call(yTrue, yPred, ops) {
        return this.weighted(sigmoidCrossEntropy(inFloats(yPred, ops), smoothed(yTrue, this.labelSmoothing, 2, ops), ops), yTrue, ops);
    }
}

/**
 * The Kullback-Leibler divergence of the output's probabilities from the targets', for one class
 * out of several: Σ y (log y - log p) over the classes, 0 where they agree. The output gives
 * scores, as SoftmaxCrossEntropy's, and log p is their log-softmax; the targets are
 * probabilities, and a term whose target is 0 (or below) is 0. It differs from
 * SoftmaxCrossEntropy only by the targets' entropy, which no weight changes: the same gradient,
 * and a loss of 0 at best (for distilling a model's probabilities into another's, say).
 */
export class KLDivergence extends Loss {
    static typeName = "klDivergence";
    static className = "KLDivergence";
    static options = [];

    call(yTrue, yPred, ops) {
        requireClassAxis(yPred, `Loss "${this.name}"`);
        const targets = inFloats(yTrue, ops);
        const counted = ops.greater(targets, 0);
        // log y of the counted targets only, so that no log(0) is taken.
        const logTargets = ops.log(ops.select(counted, targets, 1));
        const terms = ops.mul(targets, ops.sub(logTargets, ops.logSoftmax(yPred, -1)));
        return perSample(ops.reduceSum(ops.select(counted, terms, 0), [-1]), ops);
    }
}
