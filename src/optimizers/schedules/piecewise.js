// The schedules made of pieces, as Keras's: PiecewiseConstantDecay (a rate for each range of
// steps) and PolynomialDecay (from a rate to another along a power of the steps, once or in
// cycles).

import { requireBoolean, requireNumber, requirePositive, requireRate } from "../numbers.js";
import { LearningRateSchedule } from "./schedule.js";

/**
 * values[0] up to and including step boundaries[0], values[1] after it up to boundaries[1], and
 * so on: values[boundaries.length] after the last boundary, as Keras's PiecewiseConstantDecay.
 */
export class PiecewiseConstantDecay extends LearningRateSchedule {
    static typeName = "piecewiseConstantDecay";
    static className = "PiecewiseConstantDecay";
    static options = ["boundaries", "values"];

    constructor(options = {}) {
        super(options);
        const { boundaries, values } = options;
        if (!Array.isArray(boundaries) || !boundaries.every((boundary, index) => Number.isFinite(boundary) && (index === 0 || boundary > boundaries[index - 1]))) {
            throw new TypeError("\"boundaries\" must be an array of finite numbers in increasing order.");
        }
        if (!Array.isArray(values) || values.length !== boundaries.length + 1) {
            throw new TypeError("\"values\" must be an array of one more rate than there are boundaries.");
        }
        values.forEach((value, index) => requireRate(`values[${index}]`, value));
        this.boundaries = [...boundaries];
        this.values = [...values];
    }

    rateAt(step) {
        const index = this.boundaries.findIndex((boundary) => step <= boundary);
        return this.values[index === -1 ? this.boundaries.length : index];
    }

    settings() {
        return { "boundaries": [...this.boundaries], "values": [...this.values] };
    }
}

/**
 * From initialLearningRate to endLearningRate in decaySteps steps, along
 * (initial − end) · (1 − step / decaySteps)^power + end, then endLearningRate; or with cycle,
 * again from initialLearningRate over a period of the first multiple of decaySteps past the
 * step, as Keras's PolynomialDecay.
 */
export class PolynomialDecay extends LearningRateSchedule {
    static typeName = "polynomialDecay";
    static className = "PolynomialDecay";
    static options = ["initialLearningRate", "decaySteps", "endLearningRate", "power", "cycle"];

    constructor(options = {}) {
        super(options);
        const { initialLearningRate, decaySteps, endLearningRate = 0.0001, power = 1, cycle = false } = options;
        this.initialLearningRate = requireRate("initialLearningRate", initialLearningRate);
        this.decaySteps = requirePositive("decaySteps", decaySteps);
        this.endLearningRate = requireRate("endLearningRate", endLearningRate);
        this.power = requireNumber("power", power, (exponent) => exponent >= 0, "a non-negative number");
        this.cycle = requireBoolean("cycle", cycle);
    }

    rateAt(step) {
        const { initialLearningRate, decaySteps, endLearningRate, power, cycle } = this;
        // With cycle, the period is the first multiple of decaySteps that the step does not pass
        // (decaySteps itself for step 0); without, the step stops at the end of the period.
        const period = cycle ? decaySteps * (step === 0 ? 1 : Math.ceil(step / decaySteps)) : decaySteps;
        const done = (cycle ? step : Math.min(step, decaySteps)) / period;
        return (initialLearningRate - endLearningRate) * (1 - done) ** power + endLearningRate;
    }

    settings() {
        const { initialLearningRate, decaySteps, endLearningRate, power, cycle } = this;
        return { initialLearningRate, decaySteps, endLearningRate, power, cycle };
    }
}
