// Public gw.layers.

import { resolve as resolveActivation } from "../activations/index.js";
import { BATCH } from "../core/graph/batch.js";
import { formatShape, sizeOf } from "../core/graph/shape.js";
import { HeNormal, Initializer, Zeros } from "../initializers/index.js";
import { Layer } from "./layer.js";

export { Layer };

// A model input. Passes its value through unchanged.
export class Input extends Layer {
    static typeName = "input";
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
    static inputCount = 1;

    call([x], ops) {
        return ops.reshape(x, [BATCH, sizeOf(x.shape.slice(1))]);
    }
}

// A fully connected layer: activation(x * kernel + bias).
export class Dense extends Layer {
    static typeName = "dense";
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - units:             number of outputs
     * - activation:        a registered name or a function (x, ops) => value. Default: none.
     * - kernelInitializer: default HeNormal
     * - biasInitializer:   default Zeros
     * - useBias:           default true
     */
    constructor(options = {}) {
        super(options);
        const { units, activation, kernelInitializer = new HeNormal(), biasInitializer = new Zeros(), useBias = true } = options;
        if (!Number.isInteger(units) || units < 1) {
            throw new TypeError(`Layer "${this.name}": "units" must be a positive integer.`);
        }
        for (const [option, initializer] of [["kernelInitializer", kernelInitializer], ["biasInitializer", biasInitializer]]) {
            if (!(initializer instanceof Initializer)) {
                throw new TypeError(`Layer "${this.name}": "${option}" must be an initializer, e.g. new gw.initializers.HeNormal().`);
            }
        }
        this.units = units;
        // Resolved here, so that an unknown name fails where the layer is created.
        this.activation = resolveActivation(activation);
        this.kernelInitializer = kernelInitializer;
        this.biasInitializer = biasInitializer;
        this.useBias = Boolean(useBias);
    }

    build([inputShape]) {
        if (inputShape.length !== 1) {
            throw new RangeError(`Layer "${this.name}" needs a flat input (one dimension besides the batch), but got ${formatShape(inputShape)}. Put a Flatten layer in front.`);
        }
        this.kernel = this.addVariable("kernel", [inputShape[0], this.units], { "initializer": this.kernelInitializer });
        this.bias = this.useBias ? this.addVariable("bias", [this.units], { "initializer": this.biasInitializer }) : null;
    }

    call([x], ops) {
        let output = ops.matmul(x, ops.read(this.kernel));
        if (this.bias) {
            output = ops.add(output, ops.read(this.bias));
        }
        return this.activation(output, ops);
    }
}
