// Public gw.metrics. See "Losses and metrics" in docs/plans/core-architecture.md.
//
// A metric has two parts, both written in ops: update() adds one batch to accumulator
// variables, and result() computes the value from them. The accumulators are reset at the
// start of every epoch, so the value covers the whole epoch, not the last batch.

import { BATCH } from "../core/graph/batch.js";
import { nextName, typeNameOf } from "../core/naming.js";

const STATE = Symbol("gradweaver.metric.state");

// For the model: where a metric's accumulators are being declared.
export function metricState(metric) {
    return metric[STATE];
}

export class Metric {
    /**
     * @param options
     * - name:   default: generated from the class name and a counter
     * - output: index of the model output this metric measures. Default 0.
     */
    constructor(options = {}) {
        if (options === null || typeof options !== "object") {
            throw new TypeError("Metric options must be an object.");
        }
        const { name, output = 0 } = options;
        if (!Number.isInteger(output) || output < 0) {
            throw new TypeError("A metric's \"output\" must be the index of a model output.");
        }
        this.name = name ?? nextName(typeNameOf(this));
        this.output = output;
        Object.defineProperty(this, STATE, { "value": { "building": null } });
    }

    // Custom metrics: declare accumulator variables here.
    build() {}

    // Custom metrics: add one batch to the accumulators, with ops.assign().
    update(yTrue, yPred, ops) {
        throw new Error(`Metric "${this.name}" does not implement update(yTrue, yPred, ops).`);
    }

    // Custom metrics: return the value (a scalar) computed from the accumulators.
    result(ops) {
        throw new Error(`Metric "${this.name}" does not implement result(ops).`);
    }

    // Declares an accumulator. Only inside build(). Accumulators start at zero by default,
    // are never trained, and default to float64 so that long sums stay accurate.
    addVariable(name, shape, options = {}) {
        const building = this[STATE].building;
        if (!building) {
            throw new Error(`Metric "${this.name}": addVariable() can only be called inside build().`);
        }
        return building.graph.addVariable(`${building.prefix}/${name}`, shape, {
            "dtype": options.dtype ?? "float64",
            "initializer": options.initializer ?? null,
            "trainable": false
        });
    }
}

/**
 * Peak signal-to-noise ratio in decibels: 10 * log10(maxValue^2 / mean squared error).
 * The mean squared error is taken over every value seen in the epoch.
 */
export class PSNR extends Metric {
    static typeName = "psnr";

    /**
     * @param options the metric options, and
     * - maxValue: the largest value the signal can have. Default 1.
     */
    constructor(options = {}) {
        super(options);
        this.maxValue = options.maxValue ?? 1;
        if (!(this.maxValue > 0)) {
            throw new TypeError(`Metric "${this.name}": "maxValue" must be a positive number.`);
        }
    }

    build() {
        this.squaredError = this.addVariable("squaredError", []);
        this.count = this.addVariable("count", []);
    }

    update(yTrue, yPred, ops) {
        const difference = ops.cast(ops.sub(yPred, yTrue), "float64");
        const squaredError = ops.reduceSum(ops.mul(difference, difference));
        // Values in this batch: the batch size times the values per sample.
        const perSample = yPred.shape.filter((dimension) => dimension !== BATCH).reduce((a, b) => a * b, 1);
        const values = ops.mul(ops.cast(ops.dim(yPred, 0), "float64"), perSample);
        ops.assign(this.squaredError, ops.add(ops.read(this.squaredError), squaredError));
        ops.assign(this.count, ops.add(ops.read(this.count), values));
    }

    result(ops) {
        const meanSquaredError = ops.div(ops.read(this.squaredError), ops.read(this.count));
        return ops.mul(ops.log(ops.div(this.maxValue * this.maxValue, meanSquaredError)), 10 / Math.LN10);
    }
}

// How many values a batch has along all axes but the last `skip`: the batch size times the
// sizes of the other axes, as a float64 that an accumulator can add.
function valuesIn(ops, tensor, skip = 0) {
    const sizes = tensor.shape.slice(0, tensor.shape.length - skip).filter((dimension) => dimension !== BATCH);
    return ops.mul(ops.cast(ops.dim(tensor, 0), "float64"), sizes.reduce((a, b) => a * b, 1));
}

/**
 * The share of samples whose highest score is that of the true class, the class with the
 * largest target (one-hot or not). A tie for the highest score counts as right if the true
 * class is among them. For an output with more axes than [batch, classes], every position
 * counts. Each batch is counted on the device; only its count is added in float64.
 */
export class CategoricalAccuracy extends Metric {
    static typeName = "categoricalAccuracy";

    build() {
        this.right = this.addVariable("right", []);
        this.count = this.addVariable("count", []);
    }

    update(yTrue, yPred, ops) {
        if (yPred.shape.length < 2) {
            throw new RangeError(`Metric "${this.name}" needs an output with an axis of classes, such as [batch, classes]; this output has only the batch axis.`);
        }
        // 1 where a value is the largest along the class axis, 0 elsewhere.
        const largest = (values) => ops.sub(1, ops.cast(ops.greater(ops.reduceMax(values, [-1], true), values), "float32"));
        const right = ops.reduceMax(ops.mul(largest(yPred), largest(yTrue)), [-1]);
        ops.assign(this.right, ops.add(ops.read(this.right), ops.cast(ops.reduceSum(right), "float64")));
        ops.assign(this.count, ops.add(ops.read(this.count), valuesIn(ops, yPred, 1)));
    }

    result(ops) {
        return ops.div(ops.read(this.right), ops.read(this.count));
    }
}

/**
 * The share of yes-or-no answers that are right, over every value of the output. A score above
 * `threshold` means yes, and so does a target above 0.5. The default threshold, 0, suits scores
 * (it is a probability of 0.5); an output that gives probabilities needs a threshold of 0.5.
 */
export class BinaryAccuracy extends Metric {
    static typeName = "binaryAccuracy";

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
        const wrong = ops.reduceSum(ops.abs(ops.sub(answers, truths)));
        ops.assign(this.wrong, ops.add(ops.read(this.wrong), ops.cast(wrong, "float64")));
        ops.assign(this.count, ops.add(ops.read(this.count), valuesIn(ops, yPred)));
    }

    result(ops) {
        return ops.sub(1, ops.div(ops.read(this.wrong), ops.read(this.count)));
    }
}

/**
 * The mean of |prediction - target| over every value of the epoch, in the unit of the targets.
 * Each batch is summed on the device; the sums are added in float64.
 */
export class MeanAbsoluteError extends Metric {
    static typeName = "meanAbsoluteError";

    build() {
        this.total = this.addVariable("total", []);
        this.count = this.addVariable("count", []);
    }

    update(yTrue, yPred, ops) {
        const errors = ops.reduceSum(ops.abs(ops.sub(yPred, yTrue)));
        ops.assign(this.total, ops.add(ops.read(this.total), ops.cast(errors, "float64")));
        ops.assign(this.count, ops.add(ops.read(this.count), valuesIn(ops, yPred)));
    }

    result(ops) {
        return ops.div(ops.read(this.total), ops.read(this.count));
    }
}
