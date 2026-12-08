// The schedules that decay with the number of steps over a period, as Keras's: ExponentialDecay
// (rate · decayRate^(step / decaySteps)) and InverseTimeDecay (rate / (1 + decayRate · step /
// decaySteps)), each in steps or continuously (staircase).

import { requireBoolean, requireRate, requireSteps } from "../numbers.js";
import { LearningRateSchedule } from "./schedule.js";

// What both take: a starting rate, a period, a decay per period, and whether it decays at the end
// of each period only (staircase) or continuously.
class StepDecay extends LearningRateSchedule {
    constructor(options = {}) {
        super(options);
        const { initialLearningRate, decaySteps, decayRate, staircase = false } = options;
        this.initialLearningRate = requireRate("initialLearningRate", initialLearningRate);
        this.decaySteps = requireSteps("decaySteps", decaySteps);
        this.decayRate = requireRate("decayRate", decayRate);
        this.staircase = requireBoolean("staircase", staircase);
    }

    // The periods since the first step: whole ones only with staircase.
    periods(step) {
        const periods = step / this.decaySteps;
        return this.staircase ? Math.floor(periods) : periods;
    }

    settings() {
        return { "initialLearningRate": this.initialLearningRate, "decaySteps": this.decaySteps, "decayRate": this.decayRate, "staircase": this.staircase };
    }
}

/**
 * initialLearningRate · decayRate^(step / decaySteps), the exponent whole with staircase, as
 * Keras's ExponentialDecay.
 */
export class ExponentialDecay extends StepDecay {
    static typeName = "exponentialDecay";
    static className = "ExponentialDecay";
    static options = ["initialLearningRate", "decaySteps", "decayRate", "staircase"];

    rateAt(step) {
        return this.initialLearningRate * this.decayRate ** this.periods(step);
    }
}

/**
 * initialLearningRate / (1 + decayRate · step / decaySteps), the quotient whole with staircase,
 * as Keras's InverseTimeDecay.
 */
export class InverseTimeDecay extends StepDecay {
    static typeName = "inverseTimeDecay";
    static className = "InverseTimeDecay";
    static options = ["initialLearningRate", "decaySteps", "decayRate", "staircase"];

    rateAt(step) {
        return this.initialLearningRate / (1 + this.decayRate * this.periods(step));
    }
}
