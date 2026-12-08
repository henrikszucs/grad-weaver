// LearningRateSchedule: the base class of learning-rate schedules, which an optimizer takes as
// its learningRate. A schedule is an object rather than a function so that a model file can keep
// a built-in one (settings.js).

import { requireClassOptions } from "../../core/options.js";

export class LearningRateSchedule {
    static className = "LearningRateSchedule";
    static options = [];

    constructor(options = {}) {
        requireClassOptions(options, new.target, "Schedule options", "optimizers.schedules");
    }

    /**
     * The learning rate of a step: 0 for the first, as Keras's `iterations`. It is calculated on
     * the host, in doubles, and fed into the step. Subclasses implement this.
     */
    rateAt(step) {
        throw new Error("A learning-rate schedule must implement rateAt(step).");
    }

    // The options this schedule was created with, for saving (see scheduleSettings()).
    // Subclasses add their own.
    settings() {
        return {};
    }
}
