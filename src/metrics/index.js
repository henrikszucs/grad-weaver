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
