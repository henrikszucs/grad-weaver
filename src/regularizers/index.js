// Public gw.regularizers: terms of a layer's weights that training minimises besides the losses,
// so that the weights stay small (L2) or many become zero (L1), with Keras's formulas and defaults.
// A layer takes one per weight ("kernelRegularizer"), and gives it to addVariable(); the model adds
// the term to its training pass (emitPass() in model/build/forward.js), in ops, so that a saved
// model holds it.

import { requireClassOptions } from "../core/options.js";
import { requireNumber } from "../optimizers/numbers.js";

export class Regularizer {
    static className = "Regularizer";
    static options = [];

    constructor(options = {}) {
        requireClassOptions(options, new.target, "Regularizer options", "regularizers");
    }

    // Returns the term of a weight, a scalar float, made with the op builder.
    call(weight, ops) {
        throw new Error("A regularizer must implement call(weight, ops).");
    }
}

// The factor `name` of a regularizer: a finite number from 0 up, or its default.
function factorOf(options, name, fallback, type) {
    return requireNumber(name, options[name] === undefined ? fallback : options[name], (factor) => factor >= 0, "a number from 0 up", `gw.regularizers.${type}`);
}

const sumOfMagnitudes = (weight, ops) => ops.reduceSum(ops.abs(weight));
const sumOfSquares = (weight, ops) => ops.reduceSum(ops.mul(weight, weight));

/** l1 · Σ|w|: pulls every value towards 0 by the same amount, so that many end near 0. */
export class L1 extends Regularizer {
    static className = "L1";
    static options = ["l1"];

    /** @param options { l1 }: the factor, 0 or more. Default 0.01. */
    constructor(options = {}) {
        super(options);
        this.l1 = factorOf(options, "l1", 0.01, "L1");
    }

    call(weight, ops) {
        return ops.mul(sumOfMagnitudes(weight, ops), this.l1);
    }
}

/** l2 · Σw²: pulls a value towards 0 in proportion to its size, so that none grows large. */
export class L2 extends Regularizer {
    static className = "L2";
    static options = ["l2"];

    /** @param options { l2 }: the factor, 0 or more. Default 0.01. */
    constructor(options = {}) {
        super(options);
        this.l2 = factorOf(options, "l2", 0.01, "L2");
    }

    call(weight, ops) {
        return ops.mul(sumOfSquares(weight, ops), this.l2);
    }
}

/** l1 · Σ|w| + l2 · Σw² (an elastic net). */
export class L1L2 extends Regularizer {
    static className = "L1L2";
    static options = ["l1", "l2"];

    /** @param options { l1, l2 }: the factors, 0 or more. Default 0 for both. */
    constructor(options = {}) {
        super(options);
        this.l1 = factorOf(options, "l1", 0, "L1L2");
        this.l2 = factorOf(options, "l2", 0, "L1L2");
    }

    call(weight, ops) {
        return ops.add(ops.mul(sumOfMagnitudes(weight, ops), this.l1), ops.mul(sumOfSquares(weight, ops), this.l2));
    }
}
