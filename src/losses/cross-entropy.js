// The cross-entropies: of scores for one class out of several, with the true class given as
// probabilities (SoftmaxCrossEntropy) or as its number (SparseSoftmaxCrossEntropy), and of scores
// for yes-or-no answers (BinaryCrossEntropy). Each takes scores, with no activation, so that it
// cannot overflow or take the log of 0.

import { classNumbersOf, differs, ignoreClassOf, otherClasses } from "./classes.js";
import { inFloats, Loss, perSample } from "./loss.js";

/**
 * Cross-entropy for picking one class out of several. The output gives a score per class along
 * its last axis, with no activation: softmax turns the scores into probabilities. The targets
 * are the true class one-hot ([0, 1, 0]), or probabilities that add up to 1. The loss is
 * -log(the probability of the true class), calculated with log-softmax, which cannot overflow
 * or take the log of 0. An output with more axes than [batch, classes] (a class per pixel, say)
 * gives the mean over its positions.
 */
export class SoftmaxCrossEntropy extends Loss {
    static typeName = "softmaxCrossEntropy";
    static className = "SoftmaxCrossEntropy";
    static options = [];

    call(yTrue, yPred, ops) {
        if (yPred.shape.length < 2) {
            throw new RangeError(`Loss "${this.name}" needs an output with an axis of classes, such as [batch, classes]; this output has only the batch axis.`);
        }
        return perSample(ops.neg(ops.reduceSum(ops.mul(inFloats(yTrue, ops), ops.logSoftmax(yPred, -1)), [-1])), ops);
    }
}

/**
 * Cross-entropy for picking one class out of several, as SoftmaxCrossEntropy, with the true class
 * given as its number: an output of scores [batch, ..., classes] has targets [batch, ...] of
 * int32, which take far less memory than one-hot ones for many classes (a word of a large
 * vocabulary). A class number outside 0 to classes - 1 counts as a loss of 0. With
 * `ignoreClass`, the positions of that class count as 0 too: padding, say. The mean of a sample
 * is over all its positions, those included. For one-hot targets of the same classes, the loss
 * is SoftmaxCrossEntropy's, bit for bit.
 */
export class SparseSoftmaxCrossEntropy extends Loss {
    static typeName = "sparseSoftmaxCrossEntropy";
    static className = "SparseSoftmaxCrossEntropy";
    static options = ["ignoreClass"];

    /**
     * @param options the loss options, and
     * - ignoreClass: a class number whose positions do not count (padding). Default: none.
     */
    constructor(options = {}) {
        super(options);
        this.ignoreClass = ignoreClassOf(options, `Loss "${this.name}"`);
    }

    targetOf(output) {
        return classNumbersOf(output, `Loss "${this.name}"`);
    }

    call(yTrue, yPred, ops) {
        // -log p of the named class: its log-probability, with every other class's set to 0, added up.
        const logProbabilities = ops.logSoftmax(yPred, -1);
        const named = ops.reduceSum(ops.select(otherClasses(ops, yTrue, yPred.shape.at(-1)), 0, logProbabilities), [-1]);
        const losses = ops.neg(named);
        const counted = this.ignoreClass === null ? losses : ops.select(differs(ops, yTrue, this.ignoreClass), losses, 0);
        return perSample(counted, ops);
    }
}

/**
 * Cross-entropy for yes-or-no answers. Each value of the output is a score, with no activation:
 * above 0 means yes, and the sigmoid turns it into the probability of yes. The targets are 1
 * for yes and 0 for no, or probabilities. Calculated as relu(s) - s * y + log(1 + exp(-|s|)),
 * which is -(y log p + (1 - y) log(1 - p)) for p = sigmoid(s), written so that no exp() can
 * overflow whatever the score. Several values per sample (independent answers) give their mean.
 */
export class BinaryCrossEntropy extends Loss {
    static typeName = "binaryCrossEntropy";
    static className = "BinaryCrossEntropy";
    static options = [];

    call(yTrue, yPred, ops) {
        const scores = inFloats(yPred, ops);
        const loss = ops.add(
            ops.sub(ops.relu(scores), ops.mul(scores, inFloats(yTrue, ops))),
            ops.log(ops.add(ops.exp(ops.neg(ops.abs(scores))), 1))
        );
        return perSample(loss, ops);
    }
}
