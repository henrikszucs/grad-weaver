// Public gw.initializers: how a variable gets its starting values.
// Initializers run on the CPU with a seeded generator, so starting weights are identical on
// every device.

import { sizeOf } from "../core/graph/shape.js";

export class Initializer {
    /**
     * @param options { seed }: default 0. Every variable draws from its own stream of that
     *                seed (named after the variable), so runs are repeatable and two variables
     *                never get the same numbers.
     */
    constructor(options = {}) {
        this.seed = options.seed ?? 0;
    }

    // Returns the starting values for a variable of this shape, as an array of numbers.
    // `random` is a seeded stream (see core/random.js).
    initialize(shape, random) {
        throw new Error("An initializer must implement initialize(shape, random).");
    }
}

export class Zeros extends Initializer {
    initialize(shape) {
        return new Float64Array(sizeOf(shape));
    }
}

/**
 * Normal distribution with standard deviation sqrt(2 / fanIn), where fanIn is the number of
 * inputs that feed one output (He et al. 2015). Keeps the size of activations steady through
 * layers that use relu.
 */
export class HeNormal extends Initializer {
    initialize(shape, random) {
        // All dimensions but the last are inputs: [inputs, outputs] for a dense kernel.
        const fanIn = shape.length > 1 ? sizeOf(shape.slice(0, -1)) : (shape[0] ?? 1);
        const deviation = Math.sqrt(2 / fanIn);
        const values = new Float64Array(sizeOf(shape));
        for (let i = 0; i < values.length; i++) {
            values[i] = random.normal() * deviation;
        }
        return values;
    }
}
