// Saving and recreating the built-in learning-rate schedules: an optimizer's settings in a model
// file hold its schedule as a type name and options, which loading checks and creates the
// schedule from, as it does the optimizer (../settings.js).

import { CosineDecay, CosineDecayRestarts } from "./cosine.js";
import { ExponentialDecay, InverseTimeDecay } from "./decay.js";
import { PiecewiseConstantDecay, PolynomialDecay } from "./piecewise.js";

// The built-in schedules, by the name a saved model gives them.
const BUILT_IN = new Map([ExponentialDecay, PiecewiseConstantDecay, PolynomialDecay, InverseTimeDecay, CosineDecay, CosineDecayRestarts].map((type) => [type.typeName, type]));

/**
 * What a saved model records about a schedule: the type name and options of a built-in one, or
 * null for a class of the user's own (even a subclass of a built-in one), which cannot be created
 * from data.
 */
export function scheduleSettings(schedule) {
    const type = schedule?.constructor;
    if (!type || !Object.hasOwn(type, "typeName") || BUILT_IN.get(type.typeName) !== type) {
        return null;
    }
    return { "type": type.typeName, ...schedule.settings() };
}

// The schedule that scheduleSettings() describes. The settings come from a file, so they are
// checked as the schedule's own options are.
export function scheduleFromSettings(settings) {
    const type = BUILT_IN.get(settings?.type);
    if (!type) {
        throw new TypeError(`The model file names a learning-rate schedule of unknown type "${String(settings?.type)}".`);
    }
    const options = { ...settings };
    delete options.type;
    return new type(options);
}
