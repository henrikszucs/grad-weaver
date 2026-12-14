// Saving and recreating the built-in optimizers: a saved model records its optimizer as a type
// name and options, which loading checks and creates the optimizer from. See "Saving, loading
// and export" in docs/plans/2026-11-27-core-architecture.md.

import { Adadelta } from "./adadelta.js";
import { Adagrad } from "./adagrad.js";
import { Adam } from "./adam.js";
import { Adamax } from "./adamax.js";
import { AdamW } from "./adamw.js";
import { Lion } from "./lion.js";
import { Nadam } from "./nadam.js";
import { RMSprop } from "./rmsprop.js";
import { LearningRateSchedule, scheduleFromSettings, scheduleSettings } from "./schedules/index.js";
import { SGD } from "./sgd.js";

// The built-in optimizers, by the name a saved model gives them.
const BUILT_IN = new Map([SGD, RMSprop, Adagrad, Adadelta, Adam, AdamW, Adamax, Nadam, Lion].map((type) => [type.typeName, type]));

// Whether a learning rate can be saved: a number, or a built-in schedule.
const savable = (rate) => typeof rate === "number" || (rate instanceof LearningRateSchedule && scheduleSettings(rate) !== null);

/**
 * What a saved model records about its optimizer, so that loading creates it again: the type
 * name and options of a built-in optimizer, its learning rate a number or the settings of a
 * built-in schedule ({ "type": "cosineDecay", ... }); or null if it cannot be created from data:
 * a class of the user's own (even a subclass of a built-in one), or a learning rate given as a
 * function or a schedule of the user's own. A model loaded without an optimizer can then only
 * train if it is given one.
 */
export function optimizerSettings(optimizer) {
    // Of a model's phases: one per phase, or null where one of them cannot be saved.
    if (Array.isArray(optimizer)) {
        const each = optimizer.map(optimizerSettings);
        return each.includes(null) ? null : each;
    }
    const type = optimizer?.constructor;
    if (!type || !Object.hasOwn(type, "typeName") || BUILT_IN.get(type.typeName) !== type || !savable(optimizer.learningRate)) {
        return null;
    }
    return { "type": type.typeName, ...optimizer.settings() };
}

// The optimizer that optimizerSettings() describes, or null for null. The settings come from a
// file, so they are checked as the optimizer's own options are.
export function optimizerFromSettings(settings) {
    if (settings === null || settings === undefined) {
        return null;
    }
    if (Array.isArray(settings)) {
        return settings.map(optimizerFromSettings);
    }
    const type = BUILT_IN.get(settings.type);
    if (!type) {
        throw new TypeError(`The model file names an optimizer of unknown type "${String(settings.type)}".`);
    }
    const options = { ...settings };
    delete options.type;
    if (options.learningRate !== null && typeof options.learningRate === "object") {
        options.learningRate = scheduleFromSettings(options.learningRate);
    }
    return new type(options);
}
