// The top-k accuracies: the share of positions whose true class is among the k highest scores, for
// many classes of which several may fit (TopKCategoricalAccuracy, and
// SparseTopKCategoricalAccuracy for class numbers as targets). Nothing is sorted: a class is among
// the k highest where fewer than k scores are higher than its own.

import { otherClasses, requireClassAxis } from "../losses/classes.js";
import { requireNumber } from "../optimizers/numbers.js";
import { CategoricalAccuracy, largest, SparseCategoricalAccuracy } from "./accuracy.js";
import { isNumber } from "./metric.js";

const countOf = (metric, k = 5) => requireNumber("k", k, (count) => Number.isInteger(count) && count >= 1, "a whole number of 1 or more", `Metric "${metric.name}"`);

// 1 where the true class is among the k highest scores of its position, 0 elsewhere, float32
// [batch, ...]. `truth`: bools of the scores' shape, true at the true class.
function amongHighest(ops, truth, scores, k) {
    // The true class's score: the highest of the true ones, with the lowest of all in the others'
    // place (no infinity, which a GPU may not handle).
    const own = ops.reduceMax(ops.select(truth, scores, ops.reduceMin(scores, [-1], true)), [-1], true);
    const higher = ops.reduceSum(ops.cast(ops.greater(scores, own), "float32"), [-1]);
    // A position with a NaN, or whose target names no class, is never right.
    const valid = ops.logicalAnd(isNumber(ops, ops.reduceMax(scores, [-1])), ops.reduceMax(truth, [-1]));
    return ops.select(ops.logicalAnd(valid, ops.greater(k, higher)), ops.constant(1, [], "float32"), 0);
}

/**
 * The share of positions whose true class, the one with the largest target, is among the k highest
 * scores. Scores that tie with the true class's do not count against it, so with a k of 1 it is
 * CategoricalAccuracy.
 */
export class TopKCategoricalAccuracy extends CategoricalAccuracy {
    static typeName = "topKCategoricalAccuracy";
    static className = "TopKCategoricalAccuracy";
    static options = ["k"];

    /** @param options the metric options, and k: how many of the highest scores count. Default 5. */
    constructor(options = {}) {
        super(options);
        this.k = countOf(this, options.k);
    }

    rightOf(yTrue, yPred, ops) {
        return amongHighest(ops, ops.greater(largest(ops, yTrue), 0), yPred, this.k);
    }
}

/**
 * TopKCategoricalAccuracy with the true class given as its number, for SparseSoftmaxCrossEntropy:
 * with a k of 1 it is SparseCategoricalAccuracy, whose `ignoreClass` it takes too.
 */
export class SparseTopKCategoricalAccuracy extends SparseCategoricalAccuracy {
    static typeName = "sparseTopKCategoricalAccuracy";
    static className = "SparseTopKCategoricalAccuracy";
    static options = ["k"];

    /**
     * @param options the metric options, and
     * - k:           how many of the highest scores count. Default 5.
     * - ignoreClass: a class number whose positions are not counted (padding). Default: none.
     */
    constructor(options = {}) {
        super(options);
        this.k = countOf(this, options.k);
    }

    rightOf(yTrue, yPred, ops) {
        requireClassAxis(yPred, `Metric "${this.name}"`);
        return amongHighest(ops, ops.logicalNot(otherClasses(ops, yTrue, yPred.shape.at(-1))), yPred, this.k);
    }
}
