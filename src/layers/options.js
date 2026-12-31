// The checks of the options that the built-in layers share: an initializer, a regularizer, true or
// false, a count, a positive number, a number from 0 up, an integer. Each refuses anything else
// with a TypeError that names the layer and the option, where the layer is created, and returns
// the value.
// And for decode(): notStepwise(), the error of a layer that cannot work one step at a time,
// and requireStepsApart(), whether a layer's axes leave a sequence's steps alone.

import { typeNameOf } from "../core/naming.js";
import { Initializer } from "../initializers/index.js";
import { Regularizer } from "../regularizers/index.js";

// Marks the error of a layer that cannot decode (notStepwise()), which the model's build names.
export const NOT_STEPWISE = Symbol("gradweaver.layer.notStepwise");

/** The error of a layer whose decode() cannot work one step at a time: `why` says why. */
export function notStepwise(layer, why) {
    return Object.assign(new TypeError(`layer "${layer.name}" (${typeNameOf(layer)}) ${why}`), { [NOT_STEPWISE]: true });
}

// For built-in layers: checks an option that must be an initializer, and returns it. `example`
// names one for the message.
export function requireInitializer(layer, option, value, example = "HeNormal") {
    if (!(value instanceof Initializer)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be an initializer, e.g. new gw.initializers.${example}().`);
    }
    return value;
}

// For built-in layers: checks an option that must be a regularizer, or none (undefined or null), and
// returns it, or null.
export function requireRegularizer(layer, option, value) {
    if (value !== undefined && value !== null && !(value instanceof Regularizer)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a regularizer, e.g. new gw.regularizers.L2({ "l2": 0.0001 }).`);
    }
    return value ?? null;
}


/** An option that must be true or false: nothing else is taken for one of them ("false", 0). */
export function requireBoolean(layer, option, value) {
    if (typeof value !== "boolean") {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be true or false.`);
    }
    return value;
}

/**
 * Checks that the input a layer is called on has the sizes its variable `name` was built for
 * (`built`, with 1 where the variable is shared along an axis): a layer shared with an input of
 * another shape would otherwise broadcast.
 */
export function requireBuiltShape(layer, name, built, shape) {
    const given = shape.slice(1);
    if (given.length !== built.length || built.some((size, axis) => size !== 1 && size !== given[axis])) {
        throw new RangeError(`Layer "${layer.name}": its "${name}" were made for an input of [${built.join(", ")}] besides the batch dimension, but it is used on one of [${given.join(", ")}].`);
    }
}

/** A count (units, filters, heads, groups, repeats): a whole number from 1 up. */
export function requireCount(layer, option, value) {
    if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a positive integer.`);
    }
    return value;
}

/** A finite number above 0 (an epsilon). */
export function requirePositive(layer, option, value) {
    if (typeof value !== "number" || !(value > 0) || !Number.isFinite(value)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a positive number.`);
    }
    return value;
}

/** A finite number from 0 up (a slope, a deviation). */
export function requireNotNegative(layer, option, value) {
    if (typeof value !== "number" || !(value >= 0) || !Number.isFinite(value)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a number from 0 up.`);
    }
    return value;
}

/** An integer (an axis, which may count from the end). */
export function requireInteger(layer, option, value) {
    if (!Number.isInteger(value)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be an integer.`);
    }
    return value;
}

/**
 * For decode(): throws unless the axes `axis` (an integer or a list of them, negative ones from
 * the end) of an input of `rank` dimensions leave its steps, axis 1, alone, so that the layer
 * treats every step on its own.
 */
export function requireStepsApart(layer, axis, rank) {
    const axes = (Array.isArray(axis) ? axis : [axis]).map((each) => (each < 0 ? each + rank : each));
    if (axes.includes(1)) {
        throw notStepwise(layer, "works across the steps of a sequence: its \"axis\" is the steps axis, 1");
    }
}
