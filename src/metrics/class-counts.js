// ClassCounts: the base of the metrics that follow from three counts per class (Precision, Recall
// and F1 in precision-recall.js, MeanIoU in iou.js): how often the class was predicted, how often
// it was the true one, and how often it was both. Counts add up over batches and over resources.
// Yes-or-no answers are counted as two classes, 0 for no and 1 for yes.

import { differsFrom } from "../layers/mask.js";
import { classNumbersOf, ignoreClassOf, requireClassAxis } from "../losses/classes.js";
import { isNumber, Metric, requireOneOf, requireThreshold } from "./metric.js";

const KINDS = ["binary", "categorical", "sparse"];

/** top / bottom, element by element, and 0 where bottom is 0 (a class that never appears). */
export function quotient(ops, top, bottom) {
    const some = ops.greater(bottom, 0);
    return ops.select(some, ops.div(top, ops.select(some, bottom, 1)), 0);
}

// Whether each position [batch, ...] of values [batch, ..., classes] holds no NaN: the largest of
// a position with one is NaN.
const withoutNaN = (ops, values) => isNumber(ops, ops.reduceMax(values, [-1]));

export class ClassCounts extends Metric {
    static options = ["kind", "threshold", "ignoreClass"];

    /**
     * @param options the metric options, and
     * - kind:        what the output and its targets are. "binary" (the default): yes-or-no
     *                answers, every value of the output one. "categorical": a score per class on
     *                the last axis, and targets of that shape, whose largest is the true class.
     *                "sparse": the same scores, and class numbers (int32) as targets.
     * - threshold:   for "binary": a score above it means yes. Default 0.
     * - ignoreClass: for "sparse": a class number whose positions are not counted. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { kind = "binary", threshold, ignoreClass } = options;
        this.kind = requireOneOf(this, "kind", kind, KINDS);
        if (threshold !== undefined && kind !== "binary") {
            throw new TypeError(`Metric "${this.name}": "threshold" is for the kind "binary"; of classes, the one with the highest score is predicted.`);
        }
        if ((ignoreClass ?? null) !== null && kind !== "sparse") {
            throw new TypeError(`Metric "${this.name}": "ignoreClass" is for the kind "sparse", whose targets are class numbers.`);
        }
        this.threshold = requireThreshold(this, threshold ?? 0);
        this.ignoreClass = ignoreClassOf(options, `Metric "${this.name}"`);
    }

    targetOf(output) {
        return this.kind === "sparse" ? classNumbersOf(output, `Metric "${this.name}"`) : super.targetOf(output);
    }

    build(outputShape) {
        if (this.kind !== "binary") {
            requireClassAxis({ "shape": [null, ...outputShape] }, `Metric "${this.name}"`);
        }
        const classes = this.kind === "binary" ? 2 : outputShape.at(-1);
        this.right = this.addVariable("right", [classes]);
        this.predicted = this.addVariable("predicted", [classes]);
        this.actual = this.addVariable("actual", [classes]);
    }

    update(yTrue, yPred, ops) {
        const { predicted, actual, answered, known } = this.#positions(yTrue, yPred, ops);
        // Adds the positions where `counted` is true to the class that `classes` names there, in
        // int32, which is exact for a batch of any size. A number that names no class adds nothing.
        const count = (variable, classes, counted) => {
            const counts = ops.scatterAdd(classes, ops.cast(counted, "int32"), variable.shape[0]);
            ops.assign(variable, ops.add(ops.read(variable), ops.cast(counts, "float64")));
        };
        count(this.predicted, predicted, answered);
        count(this.actual, actual, known);
        count(this.right, actual, ops.logicalAnd(ops.logicalAnd(answered, known), ops.equal(predicted, actual)));
    }

    // Per position: the numbers of the predicted and of the true class (int32), and whether there
    // is one (bools): a position with a NaN score predicts no class, so its true class is missed.
    #positions(yTrue, yPred, ops) {
        if (this.kind === "binary") {
            return {
                "predicted": ops.cast(ops.greater(yPred, this.threshold), "int32"),
                "actual": ops.cast(ops.greater(yTrue, 0.5), "int32"),
                "answered": isNumber(ops, yPred),
                "known": isNumber(ops, yTrue)
            };
        }
        const predicted = ops.argMax(yPred, -1);
        const answered = withoutNaN(ops, yPred);
        if (this.kind === "categorical") {
            return { predicted, "actual": ops.argMax(yTrue, -1), answered, "known": withoutNaN(ops, yTrue) };
        }
        const counted = this.ignoreClass === null ? isNumber(ops, yTrue) : differsFrom(ops, yTrue, this.ignoreClass);
        return { predicted, "actual": yTrue, "answered": ops.logicalAnd(answered, counted), "known": counted };
    }
}
