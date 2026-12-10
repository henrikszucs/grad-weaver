// Precision, Recall and F1: how many of the answers "this class" are right, how many of a class's
// positions are found, and the harmonic mean of the two. They say more than the accuracy where
// classes are unbalanced: a model that always says "no" is right 99% of the time where 1% is "yes",
// and finds nothing.

import { ClassCounts, quotient } from "./class-counts.js";
import { requireOneOf } from "./metric.js";

const AVERAGES = ["macro", "micro", "weighted"];

// What the three share: their value for yes-or-no answers (that of "yes"), for one class, or over
// all classes. A subclass gives the value as a fraction of the counts: parts().
class ClassScore extends ClassCounts {
    static options = ["average", "classId"];

    /**
     * @param options those of ClassCounts, and for the kinds "categorical" and "sparse" one of
     * - average: how the classes' values become one. "macro" (the default): their mean, each class
     *            alike. "weighted": their mean weighted by how often each is the true class.
     *            "micro": the value of the counts of all classes added up.
     * - classId: the class whose value to give, instead of an average
     */
    constructor(options = {}) {
        super(options);
        const { average, classId = null } = options;
        if (this.kind === "binary" && (average !== undefined || classId !== null)) {
            throw new TypeError(`Metric "${this.name}": "average" and "classId" are for the kinds "categorical" and "sparse"; yes-or-no answers have one value, that of "yes".`);
        }
        if (average !== undefined && classId !== null) {
            throw new TypeError(`Metric "${this.name}" takes "average" or "classId", not both.`);
        }
        if (classId !== null && !(Number.isInteger(classId) && classId >= 0)) {
            throw new TypeError(`Metric "${this.name}": "classId" must be the number of a class.`);
        }
        this.average = requireOneOf(this, "average", average ?? "macro", AVERAGES);
        this.classId = classId;
    }

    build(outputShape) {
        super.build(outputShape);
        const [classes] = this.right.shape;
        if (this.classId !== null && this.classId >= classes) {
            throw new RangeError(`Metric "${this.name}": "classId" is ${this.classId}, but the output has ${classes} classes, numbered from 0.`);
        }
    }

    result(ops) {
        const counts = [this.right, this.predicted, this.actual].map((variable) => ops.read(variable));
        const valueOf = (each) => quotient(ops, ...this.parts(ops, ...each));
        const only = this.kind === "binary" ? 1 : this.classId;
        if (only !== null) {
            return ops.reshape(valueOf(counts.map((count) => ops.slice(count, 0, only, 1))), []);
        }
        if (this.average === "micro") {
            return valueOf(counts.map((count) => ops.reduceSum(count)));
        }
        const values = valueOf(counts);
        const actual = counts[2];
        return this.average === "macro" ? ops.reduceMean(values) : quotient(ops, ops.reduceSum(ops.mul(values, actual)), ops.reduceSum(actual));
    }
}

/** The share of the answers "this class" that are right: right / predicted. 0 without such an answer. */
export class Precision extends ClassScore {
    static typeName = "precision";
    static className = "Precision";
    static options = [];

    parts(ops, right, predicted) {
        return [right, predicted];
    }
}

/** The share of a class's positions that are found: right / actual. 0 where there are none. */
export class Recall extends ClassScore {
    static typeName = "recall";
    static className = "Recall";
    static options = [];

    parts(ops, right, predicted, actual) {
        return [right, actual];
    }
}

/**
 * The harmonic mean of precision and recall, 2 right / (predicted + actual): high only where both
 * are. 0 for a class that is neither predicted nor there.
 */
export class F1 extends ClassScore {
    static typeName = "f1";
    static className = "F1";
    static options = [];

    parts(ops, right, predicted, actual) {
        return [ops.mul(right, 2), ops.add(predicted, actual)];
    }
}
