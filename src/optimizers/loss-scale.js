// An optimizer's option lossScale, checked, and what it means for a model: loss scaling for
// float16 gradients, as PyTorch's GradScaler (model/build/loss-scale.js emits it). "auto" scales
// dynamically where the training pass calculates in float16 and not elsewhere; "dynamic" always; a
// number is a fixed scale; false none; an object a dynamic scale with these settings.

import { requireNumber } from "./numbers.js";

// GradScaler's defaults: 65,536 to start, doubled after 2,000 steps without a value that is not
// finite, halved at one.
export const DYNAMIC = Object.freeze({ "initial": 65536, "growthFactor": 2, "backoffFactor": 0.5, "growthInterval": 2000 });
const KEYS = Object.keys(DYNAMIC);

// A scale is a float32 variable: above 0, and neither 0 nor infinite once rounded to float32.
const requireScale = (name, value) => requireNumber(name, value, (scale) => Math.fround(scale) > 0 && Number.isFinite(Math.fround(scale)), "a positive number within float32's range");

/** The option lossScale, checked: "auto", "dynamic", false, a positive number, or a copy of the object. */
export function checkLossScale(value) {
    if (value === "auto" || value === "dynamic" || value === false) {
        return value;
    }
    if (typeof value === "number") {
        return requireScale("lossScale", value);
    }
    if (value === null || typeof value !== "object" || Array.isArray(value) || Object.keys(value).some((key) => !KEYS.includes(key))) {
        throw new TypeError(`"lossScale" must be "auto", "dynamic", false, a positive number (a fixed scale), or { ${KEYS.join(", ")} } (a dynamic one).`);
    }
    const checked = {};
    if (value.initial !== undefined) {
        checked.initial = requireScale("lossScale.initial", value.initial);
    }
    if (value.growthFactor !== undefined) {
        checked.growthFactor = requireNumber("lossScale.growthFactor", value.growthFactor, (factor) => factor > 1, "a number above 1");
    }
    if (value.backoffFactor !== undefined) {
        checked.backoffFactor = requireNumber("lossScale.backoffFactor", value.backoffFactor, (factor) => factor > 0 && factor < 1, "a number above 0 and below 1");
    }
    if (value.growthInterval !== undefined) {
        checked.growthInterval = requireNumber("lossScale.growthInterval", value.growthInterval, (count) => Number.isSafeInteger(count) && count >= 1 && count < 2 ** 31, "a whole number above 0");
    }
    return checked;
}

/** The option as an optimizer's settings save it: a copy, left out where it is "auto". */
export const lossScaleSettings = (lossScale) => (lossScale === "auto" ? {} : { "lossScale": typeof lossScale === "object" && lossScale !== false ? { ...lossScale } : lossScale });

/**
 * The scaling that lossScale (checked) gives a training pass that calculates in float16 or not:
 * null for none, or { initial, dynamic, growthFactor, backoffFactor, growthInterval } (a fixed
 * scale's only { initial, dynamic: false }).
 */
export function lossScaling(lossScale, float16) {
    if (lossScale === false || (lossScale === "auto" && !float16)) {
        return null;
    }
    if (typeof lossScale === "number") {
        return { "initial": lossScale, "dynamic": false };
    }
    return { ...DYNAMIC, ...(typeof lossScale === "object" ? lossScale : {}), "dynamic": true };
}
