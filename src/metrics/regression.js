// The metrics of how far predicted values are from their targets: the peak signal-to-noise
// ratio (PSNR) of images and other signals, and the mean absolute error. Both calculate in
// floats: in an integer dtype (an output of uint8 pixels) a difference would wrap.

import { real } from "../ops/definitions/rules.js";
import { Metric, valuesIn } from "./metric.js";

/**
 * Peak signal-to-noise ratio in decibels: 10 * log10(maxValue^2 / mean squared error).
 * The mean squared error is taken over every value seen in the epoch.
 */
export class PSNR extends Metric {
    static typeName = "psnr";
    static className = "PSNR";
    static options = ["maxValue"];

    /**
     * @param options the metric options, and
     * - maxValue: the largest value the signal can have. Default 1.
     */
    constructor(options = {}) {
        super(options);
        this.maxValue = options.maxValue ?? 1;
        if (typeof this.maxValue !== "number" || !(this.maxValue > 0) || !Number.isFinite(this.maxValue)) {
            throw new TypeError(`Metric "${this.name}": "maxValue" must be a positive number.`);
        }
    }

    build() {
        this.squaredError = this.addVariable("squaredError", []);
        this.count = this.addVariable("count", []);
    }

    update(yTrue, yPred, ops) {
        const difference = ops.sub(ops.cast(yPred, "float64"), ops.cast(yTrue, "float64"));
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
    static className = "MeanAbsoluteError";
    static options = [];

    build() {
        this.total = this.addVariable("total", []);
        this.count = this.addVariable("count", []);
    }

    update(yTrue, yPred, ops) {
        // In the output's dtype if it is a float, so that a GPU sums the batch; float32 otherwise.
        const inFloats = (value) => (value.dtype === real(value.dtype) ? value : ops.cast(value, real(value.dtype)));
        const errors = ops.reduceSum(ops.abs(ops.sub(inFloats(yPred), inFloats(yTrue))));
        ops.assign(this.total, ops.add(ops.read(this.total), ops.cast(errors, "float64")));
        ops.assign(this.count, ops.add(ops.read(this.count), valuesIn(ops, yPred)));
    }

    result(ops) {
        return ops.div(ops.read(this.total), ops.read(this.count));
    }
}
