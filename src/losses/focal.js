// The focal cross-entropies (Lin et al., "Focal Loss for Dense Object Detection", 2017), as
// Keras's: cross-entropies whose terms shrink where the model is already sure of the right
// answer, by (1 - p)^gamma for the probability p it gives that answer, so that training dwells on
// the examples it gets wrong (rare objects among much background, say). Of scores for yes-or-no
// answers (BinaryFocalCrossEntropy) and for one class out of several, given as probabilities
// (SoftmaxFocalCrossEntropy) or as its number (SparseSoftmaxFocalCrossEntropy). Each takes
// scores, with no activation, as the cross-entropies do.

import { classNumbersOf, differs, ignoreClassOf, otherClasses, requireClassAxis } from "./classes.js";
import { labelSmoothingOf, sigmoidCrossEntropy, smoothed } from "./cross-entropy.js";
import { inFloats, Loss, perSample, requireFraction, requireNonNegative } from "./loss.js";

// The options every focal loss has: gamma, of 0 or more (at 0 no term shrinks), and alpha, from 0
// to 1.
function focusOf(loss, options) {
    loss.gamma = requireNonNegative(loss, "gamma", options.gamma ?? 2);
    loss.alpha = requireFraction(loss, "alpha", options.alpha ?? 0.25);
}

// x^gamma of x of 0 or more. For gamma between 0 and 1, its slope gamma x^(gamma - 1) is infinite
// at x = 0, where a sure answer puts 1 - p, and 0 times it would be NaN: the power is then taken
// of 1 in x's place and set to 0, which gives a gradient of 0 there, the limit of the loss's.
function power(x, gamma, ops) {
    if (!(gamma > 0 && gamma < 1)) {
        return ops.pow(x, gamma);
    }
    const positive = ops.greater(x, 0);
    return ops.select(positive, ops.pow(ops.select(positive, x, 1), gamma), 0);
}

// (1 - p)^gamma of log-probabilities log p, with 1 - p as -expm1(log p): exact where p is near 1.
const focus = (logProbabilities, gamma, ops) => power(ops.neg(ops.expm1(logProbabilities)), gamma, ops);

/**
 * The focal cross-entropy of yes-or-no answers: BinaryCrossEntropy's of scores, each value's
 * times (1 - pt)^gamma, where pt is the probability given the right answer: p for yes, 1 - p for
 * no. With class balancing, a yes counts alpha and a no 1 - alpha besides. Several values per
 * sample give their mean.
 */
export class BinaryFocalCrossEntropy extends Loss {
    static typeName = "binaryFocalCrossEntropy";
    static className = "BinaryFocalCrossEntropy";
    static options = ["gamma", "alpha", "applyClassBalancing", "labelSmoothing"];

    /**
     * @param options the loss options, and
     * - gamma: how much a sure answer's term shrinks, a number of 0 or more. Default 2.
     * - alpha: the weight of a yes with class balancing, from 0 to 1 (a no's is 1 - alpha).
     *          Default 0.25.
     * - applyClassBalancing: weigh yes and no by alpha and 1 - alpha. Default false.
     * - labelSmoothing: from 0 to 1, as BinaryCrossEntropy's. Default 0.
     */
    constructor(options = {}) {
        super(options);
        focusOf(this, options);
        const { applyClassBalancing = false } = options;
        if (typeof applyClassBalancing !== "boolean") {
            throw new TypeError(`Loss "${this.name}": "applyClassBalancing" must be true or false.`);
        }
        this.applyClassBalancing = applyClassBalancing;
        this.labelSmoothing = labelSmoothingOf(this, options);
    }

    call(yTrue, yPred, ops) {
        const scores = inFloats(yPred, ops);
        const targets = smoothed(yTrue, this.labelSmoothing, 2, ops);
        const no = ops.sub(1, targets);
        // 1 - pt = y (1 - p) + (1 - y) p, with 1 - p as sigmoid(-s): exact where p is near 1.
        const wrong = ops.add(ops.mul(targets, ops.sigmoid(ops.neg(scores))), ops.mul(no, ops.sigmoid(scores)));
        const losses = ops.mul(power(wrong, this.gamma, ops), sigmoidCrossEntropy(scores, targets, ops));
        if (!this.applyClassBalancing) {
            return perSample(losses, ops);
        }
        const weights = ops.add(ops.mul(targets, this.alpha), ops.mul(no, 1 - this.alpha));
        return perSample(ops.mul(weights, losses), ops);
    }
}

/**
 * The focal cross-entropy for picking one class out of several, from scores as
 * SoftmaxCrossEntropy's: -alpha (1 - p)^gamma log p of the true class's probability p, or with
 * targets of probabilities the sum of each class's such term times its target. An output with
 * more axes than [batch, classes] gives the mean over its positions.
 */
export class SoftmaxFocalCrossEntropy extends Loss {
    static typeName = "softmaxFocalCrossEntropy";
    static className = "SoftmaxFocalCrossEntropy";
    static options = ["gamma", "alpha", "labelSmoothing"];

    /**
     * @param options the loss options, and
     * - gamma: how much a sure answer's term shrinks, a number of 0 or more. Default 2.
     * - alpha: the weight of every term, from 0 to 1. Default 0.25.
     * - labelSmoothing: from 0 to 1, as SoftmaxCrossEntropy's. Default 0.
     */
    constructor(options = {}) {
        super(options);
        focusOf(this, options);
        this.labelSmoothing = labelSmoothingOf(this, options);
    }

    call(yTrue, yPred, ops) {
        requireClassAxis(yPred, `Loss "${this.name}"`);
        const targets = smoothed(yTrue, this.labelSmoothing, yPred.shape.at(-1), ops);
        const logProbabilities = ops.logSoftmax(yPred, -1);
        const terms = ops.mul(focus(logProbabilities, this.gamma, ops), ops.mul(targets, logProbabilities));
        return perSample(ops.mul(ops.reduceSum(terms, [-1]), -this.alpha), ops);
    }
}

/**
 * SoftmaxFocalCrossEntropy with the true class given as its number, as SparseSoftmaxCrossEntropy
 * takes it: targets [batch, ...] of int32 for scores [batch, ..., classes]. A class number
 * outside 0 to classes - 1 counts as a loss of 0, and so do the positions of `ignoreClass`. The
 * loss of one-hot targets of the same classes is SoftmaxFocalCrossEntropy's, bit for bit.
 */
export class SparseSoftmaxFocalCrossEntropy extends Loss {
    static typeName = "sparseSoftmaxFocalCrossEntropy";
    static className = "SparseSoftmaxFocalCrossEntropy";
    static options = ["gamma", "alpha", "ignoreClass"];

    /**
     * @param options the loss options, and
     * - gamma: how much a sure answer's term shrinks, a number of 0 or more. Default 2.
     * - alpha: the weight of every term, from 0 to 1. Default 0.25.
     * - ignoreClass: a class number whose positions do not count (padding). Default: none.
     */
    constructor(options = {}) {
        super(options);
        focusOf(this, options);
        this.ignoreClass = ignoreClassOf(options, `Loss "${this.name}"`);
    }

    targetOf(output) {
        return classNumbersOf(output, `Loss "${this.name}"`);
    }

    call(yTrue, yPred, ops) {
        // log p of the named class, as SparseSoftmaxCrossEntropy finds it: 0 where none is named,
        // so that p is 1 and the term 0.
        const logProbabilities = ops.logSoftmax(yPred, -1);
        const named = ops.reduceSum(ops.select(otherClasses(ops, yTrue, yPred.shape.at(-1)), 0, logProbabilities), [-1]);
        const losses = ops.mul(ops.mul(focus(named, this.gamma, ops), named), -this.alpha);
        const counted = this.ignoreClass === null ? losses : ops.select(differs(ops, yTrue, this.ignoreClass), losses, 0);
        return perSample(counted, ops);
    }
}
