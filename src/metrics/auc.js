// AUC: the area under the ROC curve or the precision-recall curve of yes-or-no answers, which
// measures how well the scores put "yes" above "no" whatever threshold is chosen. As Keras's, it is
// an approximation from counts at evenly spaced thresholds, since the exact area needs every score
// of the epoch sorted.

import { inDType } from "../activations/shared.js";
import { inFloats } from "../losses/loss.js";
import { requireNumber } from "../optimizers/numbers.js";
import { quotient } from "./class-counts.js";
import { isNumber, Metric, requireOneOf } from "./metric.js";

const CURVES = ["roc", "pr"];

export class AUC extends Metric {
    static typeName = "auc";
    static className = "AUC";
    static options = ["curve", "thresholds", "fromScores"];

    /**
     * @param options the metric options, and
     * - curve:      "roc" (the default): the share of "yes" found over the share of "no" taken for
     *               "yes": 1 is perfect, 0.5 guessing. "pr": precision over recall, which says more
     *               where "yes" is rare.
     * - thresholds: how many thresholds, from 0 to 1, the curve is calculated at. Default 200.
     * - fromScores: true (the default): the output gives scores, which the sigmoid turns into
     *               probabilities. false: it gives probabilities.
     */
    constructor(options = {}) {
        super(options);
        const { curve = "roc", thresholds = 200, fromScores = true } = options;
        const who = `Metric "${this.name}"`;
        this.curve = requireOneOf(this, "curve", curve, CURVES);
        this.thresholds = requireNumber("thresholds", thresholds, (count) => Number.isInteger(count) && count >= 2, "a whole number of 2 or more", who);
        if (typeof fromScores !== "boolean") {
            throw new TypeError(`${who}: "fromScores" must be true or false.`);
        }
        this.fromScores = fromScores;
    }

    // A bucket between each two thresholds: how many positions of each kind have their probability
    // there, above the lower threshold and up to the higher one (the first holds 0 too).
    build() {
        this.positives = this.addVariable("positives", [this.thresholds - 1]);
        this.negatives = this.addVariable("negatives", [this.thresholds - 1]);
    }

    update(yTrue, yPred, ops) {
        const buckets = this.thresholds - 1;
        const yes = ops.greater(yTrue, 0.5);
        const values = inFloats(yPred, ops);
        // In float32 at least: a narrower float cannot tell the buckets apart.
        const wide = values.dtype === "float64" ? values : inDType(ops, values, "float32");
        const probabilities = this.fromScores ? ops.sigmoid(wide) : ops.clip(wide, 0, 1);
        // A NaN is as wrong as can be: a "yes" in the lowest bucket, a "no" in the highest.
        const usable = ops.select(isNumber(ops, yPred), probabilities, ops.select(yes, ops.constant(0, [], wide.dtype), 1));
        const bucket = ops.cast(ops.clip(ops.sub(ops.ceil(ops.mul(usable, buckets)), 1), 0, buckets - 1), "int32");
        const count = (variable, counted) => {
            const counts = ops.scatterAdd(bucket, ops.cast(counted, "int32"), buckets);
            ops.assign(variable, ops.add(ops.read(variable), ops.cast(counts, "float64")));
        };
        count(this.positives, yes);
        count(this.negatives, ops.logicalNot(yes));
    }

    result(ops) {
        // Per bucket, how many positions count as "yes" at its lower threshold, and at its higher
        // one: those in this bucket or above it, and those above it.
        const at = (variable) => [false, true].map((above) => ops.cumulativeSum(ops.read(variable), 0, above, true));
        const positives = ops.reduceSum(ops.read(this.positives));
        const [right, rightAbove] = at(this.positives);
        const [wrong, wrongAbove] = at(this.negatives);
        if (this.curve === "roc") {
            // Trapezoids between the points (wrong / negatives, right / positives).
            const areas = ops.mul(ops.sub(wrong, wrongAbove), ops.div(ops.add(right, rightAbove), 2));
            return quotient(ops, ops.reduceSum(areas), ops.mul(positives, ops.reduceSum(ops.read(this.negatives))));
        }
        // Between two points of the precision-recall curve, right answers grow linearly with all
        // answers, and precision does not (Davis and Goadrich 2006): the area is an integral with
        // a logarithm.
        const answers = ops.add(right, wrong);
        const answersAbove = ops.add(rightAbove, wrongAbove);
        const more = ops.sub(right, rightAbove);
        const slope = quotient(ops, more, ops.sub(answers, answersAbove));
        const intercept = ops.sub(rightAbove, ops.mul(slope, answersAbove));
        const both = ops.logicalAnd(ops.greater(answers, 0), ops.greater(answersAbove, 0));
        const ratio = ops.select(both, quotient(ops, answers, answersAbove), 1);
        const areas = ops.mul(slope, ops.add(more, ops.mul(intercept, ops.log(ratio))));
        return quotient(ops, ops.reduceSum(areas), positives);
    }
}
