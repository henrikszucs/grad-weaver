// The accuracy metrics: the share of right answers, for picking one class out of several
// (CategoricalAccuracy, and SparseCategoricalAccuracy for class numbers as targets) and for
// yes-or-no answers (BinaryAccuracy).

import { differsFrom } from "../layers/mask.js";
import { classNumbersOf, ignoreClassOf, otherClasses, requireClassAxis } from "../losses/classes.js";
import { Metric, valuesIn } from "./metric.js";

// True where a value is a number, false where it is NaN: a number is above 0 or below 1, and a
// NaN is neither.
const isNumber = (ops, values) => ops.maximum(ops.greater(values, 0), ops.greater(1, values));

// 1 where a score is the largest of its position (along the last axis), 0 elsewhere, and 0
// everywhere in a position with a NaN: there the largest is NaN, which nothing is compared with,
// and a model whose scores are NaN has no right answers.
function largest(ops, values) {
    const top = ops.reduceMax(values, [-1], true);
    return ops.select(isNumber(ops, top), ops.sub(1, ops.cast(ops.greater(top, values), "float32")), 0);
}

// What the accuracies of one class out of several share: the right answers and the positions
// counted, added up over the epoch, and their quotient.
class ClassAccuracy extends Metric {
    build() {
        this.right = this.addVariable("right", []);
        this.count = this.addVariable("count", []);
    }

    // Adds a batch: `right`, 1 or 0 per position, summed on the device, and its count, a float64
    // that countOf() emits (after the total is read).
    addBatch(ops, right, countOf) {
        ops.assign(this.right, ops.add(ops.read(this.right), ops.cast(ops.reduceSum(right), "float64")));
        ops.assign(this.count, ops.add(ops.read(this.count), countOf()));
    }

    result(ops) {
        return ops.div(ops.read(this.right), ops.read(this.count));
    }
}

/**
 * The share of samples whose highest score is that of the true class, the class with the
 * largest target (one-hot or not). A tie for the highest score counts as right if the true
 * class is among them. For an output with more axes than [batch, classes], every position
 * counts. Each batch is counted on the device; only its count is added in float64.
 */
export class CategoricalAccuracy extends ClassAccuracy {
    static typeName = "categoricalAccuracy";
    static className = "CategoricalAccuracy";
    static options = [];

    update(yTrue, yPred, ops) {
        requireClassAxis(yPred, `Metric "${this.name}"`);
        const right = ops.reduceMax(ops.mul(largest(ops, yPred), largest(ops, yTrue)), [-1]);
        this.addBatch(ops, right, () => valuesIn(ops, yPred, 1));
    }
}

/**
 * CategoricalAccuracy with the true class given as its number, for SparseSoftmaxCrossEntropy:
 * targets [batch, ...] of int32 for scores [batch, ..., classes]. Right where the named class's
 * score is the highest (a tie counts as right); a class number outside 0 to classes - 1 is never
 * right. With `ignoreClass`, the positions of that class are not counted at all.
 */
export class SparseCategoricalAccuracy extends ClassAccuracy {
    static typeName = "sparseCategoricalAccuracy";
    static className = "SparseCategoricalAccuracy";
    static options = ["ignoreClass"];

    /**
     * @param options the metric options, and
     * - ignoreClass: a class number whose positions are not counted (padding). Default: none.
     */
    constructor(options = {}) {
        super(options);
        this.ignoreClass = ignoreClassOf(options, `Metric "${this.name}"`);
    }

    targetOf(output) {
        return classNumbersOf(output, `Metric "${this.name}"`);
    }

    update(yTrue, yPred, ops) {
        // 1 where the named class's score is among the largest of its position.
        let right = ops.reduceMax(ops.select(otherClasses(ops, yTrue, yPred.shape.at(-1)), 0, largest(ops, yPred)), [-1]);
        let count = valuesIn(ops, yPred, 1);
        if (this.ignoreClass !== null) {
            const counted = differsFrom(ops, yTrue, this.ignoreClass);
            right = ops.select(counted, right, 0);
            count = ops.cast(ops.reduceSum(ops.cast(counted, "int32")), "float64");
        }
        this.addBatch(ops, right, () => count);
    }
}

/**
 * The share of yes-or-no answers that are right, over every value of the output. A score above
 * `threshold` means yes, and so does a target above 0.5. The default threshold, 0, suits scores
 * (it is a probability of 0.5); an output that gives probabilities needs a threshold of 0.5. A
 * score that is NaN is a wrong answer.
 */
export class BinaryAccuracy extends Metric {
    static typeName = "binaryAccuracy";
    static className = "BinaryAccuracy";
    static options = ["threshold"];

    /**
     * @param options the metric options, and
     * - threshold: a score above it means yes. Default 0.
     */
    constructor(options = {}) {
        super(options);
        this.threshold = options.threshold ?? 0;
        if (typeof this.threshold !== "number" || Number.isNaN(this.threshold)) {
            throw new TypeError(`Metric "${this.name}": "threshold" must be a number.`);
        }
    }

    build() {
        this.wrong = this.addVariable("wrong", []);
        this.count = this.addVariable("count", []);
    }

    update(yTrue, yPred, ops) {
        // An answer and a target, each 1 for yes and 0 for no, differ by 1 where it is wrong.
        const answers = ops.cast(ops.greater(yPred, this.threshold), "float32");
        const truths = ops.cast(ops.greater(yTrue, 0.5), "float32");
        const wrong = ops.reduceSum(ops.select(isNumber(ops, yPred), ops.abs(ops.sub(answers, truths)), 1));
        ops.assign(this.wrong, ops.add(ops.read(this.wrong), ops.cast(wrong, "float64")));
        ops.assign(this.count, ops.add(ops.read(this.count), valuesIn(ops, yPred)));
    }

    result(ops) {
        return ops.sub(1, ops.div(ops.read(this.wrong), ops.read(this.count)));
    }
}
