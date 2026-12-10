// The basic layers: Input (a model input), Flatten (each sample becomes one row of values)
// and Dense (a fully connected layer, on the last axis).

import { resolve as resolveActivation } from "../activations/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape, sizeOf } from "../core/graph/shape.js";
import { HeNormal, Zeros } from "../initializers/index.js";
import { Layer, requireInitializer, requireRegularizer } from "./layer.js";
import { requireBoolean, requireCount } from "./options.js";

// A model input. Passes its value through unchanged.
export class Input extends Layer {
    static typeName = "input";
    static stepwise = true;
    static className = "Input";
    static options = [];
    static inputCount = 1;

    constructor(options = {}) {
        if (options.shape === undefined) {
            throw new TypeError("An Input layer needs a \"shape\" (without the batch dimension).");
        }
        super(options);
    }

    call([x]) {
        return x;
    }
}

// Turns each sample into one row of values: [batch, a, b, ...] becomes [batch, a * b * ...].
export class Flatten extends Layer {
    static typeName = "flatten";
    static className = "Flatten";
    static options = [];
    static inputCount = 1;

    call([x], ops) {
        if (!isBatch(x.shape[0])) {
            throw new RangeError(`Layer "${this.name}" needs the batch dimension first, but got ${formatShape(x.shape)}.`);
        }
        return ops.reshape(x, [x.shape[0], sizeOf(x.shape.slice(1))]);
    }
}

// A fully connected layer: activation(x * kernel + bias), on the last axis of its input:
// [batch, features] gives [batch, units], and [batch, steps, features] gives [batch, steps, units]
// (the same weights for every step).
export class Dense extends Layer {
    static typeName = "dense";
    static stepwise = true;
    static className = "Dense";
    static options = ["units", "activation", "kernelInitializer", "biasInitializer", "useBias", "kernelRegularizer", "biasRegularizer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - units:             number of outputs
     * - activation:        a registered name or a function (x, ops) => value. Default: none.
     * - kernelInitializer: default HeNormal
     * - biasInitializer:   default Zeros
     * - useBias:           default true
     * - kernelRegularizer, biasRegularizer: a term of the weight that training minimises
     *                      (gw.regularizers). Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { units, activation, kernelInitializer = new HeNormal(), biasInitializer = new Zeros(), useBias = true } = options;
        this.units = requireCount(this, "units", units);
        requireInitializer(this, "kernelInitializer", kernelInitializer);
        requireInitializer(this, "biasInitializer", biasInitializer);
        // Resolved here, so that an unknown name fails where the layer is created.
        this.activation = resolveActivation(activation);
        this.kernelInitializer = kernelInitializer;
        this.biasInitializer = biasInitializer;
        this.useBias = requireBoolean(this, "useBias", useBias);
        this.kernelRegularizer = requireRegularizer(this, "kernelRegularizer", options.kernelRegularizer);
        this.biasRegularizer = requireRegularizer(this, "biasRegularizer", options.biasRegularizer);
    }

    build([inputShape]) {
        if (inputShape.length === 0) {
            throw new RangeError(`Layer "${this.name}" needs an input with at least one dimension besides the batch, but got ${formatShape(inputShape)}.`);
        }
        this.kernel = this.addVariable("kernel", [inputShape.at(-1), this.units], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer });
        this.bias = this.useBias ? this.addVariable("bias", [this.units], { "initializer": this.biasInitializer, "regularizer": this.biasRegularizer }) : null;
    }

    call([x], ops) {
        let output = ops.matmul(x, ops.read(this.kernel));
        if (this.bias) {
            output = ops.add(output, ops.read(this.bias));
        }
        return this.activation(output, ops);
    }
}
