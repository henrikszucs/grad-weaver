// Public gw.losses. A loss is written in ops, like a layer, so it runs on every backend.

import { nextName, typeNameOf } from "../core/naming.js";

export class Loss {
    constructor(options = {}) {
        if (options === null || typeof options !== "object") {
            throw new TypeError("Loss options must be an object.");
        }
        this.name = options.name ?? nextName(typeNameOf(this));
    }

    // Custom losses: return one value per sample (shape [batch]).
    // `yTrue` and `yPred` have the shape of the model output, with the batch dimension.
    call(yTrue, yPred, ops) {
        throw new Error(`Loss "${this.name}" does not implement call(yTrue, yPred, ops).`);
    }
}

// The mean over every axis but the batch: one value per sample.
function perSample(values, ops) {
    const axes = values.shape.slice(1).map((_, index) => index + 1);
    return axes.length > 0 ? ops.reduceMean(values, axes) : values;
}

// The mean of the squared differences over all values of a sample.
export class MeanSquaredError extends Loss {
    static typeName = "meanSquaredError";

    call(yTrue, yPred, ops) {
        const difference = ops.sub(yPred, yTrue);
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

    call(yTrue, yPred, ops) {
        if (yPred.shape.length < 2) {
            throw new RangeError(`Loss "${this.name}" needs an output with an axis of classes, such as [batch, classes]; this output has only the batch axis.`);
        }
        return perSample(ops.neg(ops.reduceSum(ops.mul(yTrue, ops.logSoftmax(yPred, -1)), [-1])), ops);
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

    call(yTrue, yPred, ops) {
        const loss = ops.add(
            ops.sub(ops.relu(yPred), ops.mul(yPred, yTrue)),
            ops.log(ops.add(ops.exp(ops.neg(ops.abs(yPred))), 1))
        );
        return perSample(loss, ops);
    }
}
