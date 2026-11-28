// The metrics of how far predicted values are from their targets: the peak signal-to-noise
// ratio (PSNR) of images and other signals, and the mean absolute error.

import { Metric, valuesIn } from "./metric.js";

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
        const values = valuesIn(ops, yPred);
        ops.assign(this.squaredError, ops.add(ops.read(this.squaredError), squaredError));
        ops.assign(this.count, ops.add(ops.read(this.count), values));
    }

    result(ops) {
        const meanSquaredError = ops.div(ops.read(this.squaredError), ops.read(this.count));
        return ops.mul(ops.log(ops.div(this.maxValue * this.maxValue, meanSquaredError)), 10 / Math.LN10);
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
