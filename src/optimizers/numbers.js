// The checks of the numeric options of optimizers and learning-rate schedules, which the losses
// and metrics use too: a finite number in a range, refused with a TypeError that names the option
// (and the loss or metric whose option it is).

// An option that must be a finite number; `allowed` says which, for the message. `who`, if given,
// names the loss or metric whose option it is (`Loss "huber"`), before the option.
export function requireNumber(name, value, fits, allowed, who) {
    if (typeof value !== "number" || !Number.isFinite(value) || !fits(value)) {
        throw new TypeError(`${who === undefined ? "" : `${who}: `}"${name}" must be ${allowed}.`);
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

// A finite number above 0: an epsilon, a bound, a count of steps that a schedule divides by.
export const requirePositive = (name, value, who) => requireNumber(name, value, (positive) => positive > 0, "a positive number", who);

// The decay of a running average (a beta, a rho): at least 0 and below 1.
export const requireDecay = (name, value) => requireNumber(name, value, (decay) => decay >= 0 && decay < 1, "at least 0 and below 1");

// A share, of a momentum or a direction: from 0 to 1.
export const requireShare = (name, value) => requireNumber(name, value, (share) => share >= 0 && share <= 1, "from 0 to 1");
