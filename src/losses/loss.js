// The Loss base class, which every loss extends, and what the built-in losses share: calculating
// in floats, one value per sample, Keras's epsilon, and the checks of their options. A loss is written in ops,
// like a layer, so it runs on every backend. The built-in ones calculate in floats: an output of
// integers or bools (and its targets) is cast to float32 first, since a difference would wrap in
// an integer dtype.

import { inDType } from "../activations/shared.js";
import { nextName, requireName, typeNameOf } from "../core/naming.js";
import { requireClassOptions } from "../core/options.js";
import { real } from "../ops/definitions/rules.js";
import { requireNumber } from "../optimizers/numbers.js";

// Keras's epsilon, which keeps a division or a logarithm away from 0.
export const EPSILON = 1e-7;

export class Loss {
    static className = "Loss";
    static options = ["name"];

    constructor(options = {}) {
        requireClassOptions(options, new.target, "Loss options", "losses");
        requireName(options.name, "A loss's");
        this.name = options.name ?? nextName(typeNameOf(this));
    }

    // Custom losses: return one value per sample (shape [batch]). `yPred` is the model output,
    // with the batch dimension, and `yTrue` its targets, as targetOf() describes them.
    call(yTrue, yPred, ops) {
        throw new Error(`Loss "${this.name}" does not implement call(yTrue, yPred, ops).`);
    }

    // The targets this loss compares an output with: { shape, dtype }, the shape with the batch
    // dimension first. By default the output's own: one target value per output value. A loss
    // with targets of another kind (class numbers) overrides it.
    targetOf(output) {
        return { "shape": [...output.shape], "dtype": output.dtype };
    }
}

// A value in the dtype a loss calculates in: its own if it is a float, float32 otherwise.
export const inFloats = (value, ops) => inDType(ops, value, real(value.dtype));

// The mean over every axis but the batch: one value per sample.
export function perSample(values, ops) {
    const axes = values.shape.slice(1).map((_, index) => index + 1);
    return axes.length > 0 ? ops.reduceMean(values, axes) : values;
}

// A loss's option that must be a positive finite number.
export const requirePositive = (loss, name, value) => requireNumber(name, value, (positive) => positive > 0, "a positive number", `Loss "${loss.name}"`);

// A loss's option that must be a finite number of 0 or more.
export const requireNonNegative = (loss, name, value) => requireNumber(name, value, (number) => number >= 0, "a number of 0 or more", `Loss "${loss.name}"`);

// A loss's option that must be a number from 0 to 1.
export const requireFraction = (loss, name, value) => requireNumber(name, value, (fraction) => fraction >= 0 && fraction <= 1, "a number from 0 to 1", `Loss "${loss.name}"`);
