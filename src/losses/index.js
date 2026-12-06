// Public gw.losses. A loss is written in ops, like a layer, so it runs on every backend. The
// built-in ones calculate in floats: an output of integers or bools (and its targets) is cast to
// float32 first, since a difference would wrap in an integer dtype.

import { nextName, requireName, typeNameOf } from "../core/naming.js";
import { requireClassOptions } from "../core/options.js";
import { real } from "../ops/definitions/rules.js";
import { classNumbersOf, differs, ignoreClassOf, otherClasses } from "./classes.js";

export class Loss {
    static className = "Loss";
    static options = ["name"];

    constructor(options = {}) {
        requireClassOptions(options, new.target, "Loss options", "losses");
        requireName(options.name, "A loss's");
        this.name = options.name ?? nextName(typeNameOf(this));
    }

    // Custom losses: return one value per sample (shape [batch]). `yPred` is the model output,
    // with the batch dimension, and `yTrue` its targets, as targetOf() describes them.
    call(yTrue, yPred, ops) {
        throw new Error(`Loss "${this.name}" does not implement call(yTrue, yPred, ops).`);
    }

    // The targets this loss compares an output with: { shape, dtype }, the shape with the batch
    // dimension first. By default the output's own: one target value per output value. A loss
    // with targets of another kind (class numbers) overrides it.
    targetOf(output) {
        return { "shape": [...output.shape], "dtype": output.dtype };
    }
}

// A value in the dtype a loss calculates in: its own if it is a float, float32 otherwise.
function inFloats(value, ops) {
    const dtype = real(value.dtype);
    return value.dtype === dtype ? value : ops.cast(value, dtype);
}

// The mean over every axis but the batch: one value per sample.
function perSample(values, ops) {
    const axes = values.shape.slice(1).map((_, index) => index + 1);
    return axes.length > 0 ? ops.reduceMean(values, axes) : values;
}

// The mean of the squared differences over all values of a sample.
export class MeanSquaredError extends Loss {
    static typeName = "meanSquaredError";
    static className = "MeanSquaredError";
    static options = [];

    call(yTrue, yPred, ops) {
        const difference = ops.sub(inFloats(yPred, ops), inFloats(yTrue, ops));
        return perSample(ops.mul(difference, difference), ops);
    }
}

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
