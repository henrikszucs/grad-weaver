// The checks of the options that the built-in layers share: true or false, a count, a positive
// number, a number from 0 up, an integer. Each refuses anything else with a TypeError that names
// the layer and the option, where the layer is created, and returns the value.

/** An option that must be true or false: nothing else is taken for one of them ("false", 0). */
export function requireBoolean(layer, option, value) {
    if (typeof value !== "boolean") {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be true or false.`);
    }
    return value;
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
