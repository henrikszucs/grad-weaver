// The checks of the numeric options of optimizers and learning-rate schedules: a finite number in
// a range, or a whole number of steps, refused with a TypeError that names the option.

// An option that must be a finite number; `allowed` says which, for the message.
export function requireNumber(name, value, fits, allowed) {
    if (typeof value !== "number" || !Number.isFinite(value) || !fits(value)) {
        throw new TypeError(`"${name}" must be ${allowed}.`);
    }
    return value;
}

// An option that must be true or false.
export function requireBoolean(name, value) {
    if (typeof value !== "boolean") {
        throw new TypeError(`"${name}" must be true or false.`);
    }
    return value;
}

// A rate: a finite number of at least 0.
export const requireRate = (name, value) => requireNumber(name, value, (rate) => rate >= 0, "a non-negative number");

// A count of steps that a schedule divides by: a finite number above 0.
export const requireSteps = (name, value) => requireNumber(name, value, (steps) => steps > 0, "a positive number");
