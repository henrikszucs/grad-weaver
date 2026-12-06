// Public gw.initializers: how a variable gets its starting values.
// Initializers run on the CPU with a seeded generator, so starting weights do not depend on
// the device a model runs on.

import { sizeOf } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { requireClassOptions } from "../core/options.js";

export class Initializer {
    static className = "Initializer";
    static options = ["seed"];

    /**
     * @param options { seed }: default 0. Every variable draws from its own stream of that
     *                seed, so runs are repeatable and variables get unrelated numbers. The
     *                stream is named after the variable: by the layer's name if it was given
     *                one, by the layer's position in the model otherwise (see
     *                src/model/build/layers.js).
     */
    constructor(options = {}) {
        requireClassOptions(options, new.target, "Initializer options", "initializers");
        this.seed = requireSeed(options.seed ?? 0, "An initializer's \"seed\"");
    }

    // Returns the starting values for a variable of this shape, as an array of numbers.
    // `random` is a seeded stream (see core/random.js).
    initialize(shape, random) {
        throw new Error("An initializer must implement initialize(shape, random).");
    }
}

export class Zeros extends Initializer {
    static className = "Zeros";
    static options = [];

    initialize(shape) {
        return new Float64Array(sizeOf(shape));
    }
}

export class Ones extends Initializer {
    static className = "Ones";
    static options = [];

    initialize(shape) {
        return new Float64Array(sizeOf(shape)).fill(1);
    }
}

/**
 * Uniform between `min` and `max`: by default from -0.05 to 0.05, which is what an Embedding
 * starts with.
 */
export class RandomUniform extends Initializer {
    static className = "RandomUniform";
    static options = ["min", "max"];

    /**
     * @param options the initializer options, and
     * - min, max: the range. Default -0.05 and 0.05.
     */
    constructor(options = {}) {
        super(options);
        const { min = -0.05, max = 0.05 } = options;
        if (!Number.isFinite(min) || !Number.isFinite(max) || !(min < max)) {
            throw new TypeError("RandomUniform needs finite numbers \"min\" and \"max\", with \"min\" below \"max\".");
        }
        this.min = min;
        this.max = max;
    }

    initialize(shape, random) {
        const values = new Float64Array(sizeOf(shape));
        for (let i = 0; i < values.length; i++) {
            values[i] = this.min + random.uniform() * (this.max - this.min);
        }
        return values;
    }
}

/**
 * Normal distribution with standard deviation sqrt(2 / fanIn), where fanIn is the number of
 * inputs that feed one output (He et al. 2015). Keeps the size of activations steady through
 * layers that use relu.
 */
export class HeNormal extends Initializer {
    static className = "HeNormal";
    static options = [];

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

/**
 * Uniform between -limit and limit, with limit = sqrt(6 / (fanIn + fanOut)) (Glorot & Bengio
 * 2010): keeps the size of activations and gradients steady through layers without relu. The
 * default of MultiHeadAttention's projections, and of a Dense layer in Keras. As in Keras, a
 * kernel [inputs, outputs] has those fans, and a convolution kernel [height, width, in, out] has
 * them times height * width.
 */
export class GlorotUniform extends Initializer {
    static className = "GlorotUniform";
    static options = [];

    initialize(shape, random) {
        const field = shape.length > 2 ? sizeOf(shape.slice(0, -2)) : 1;
        const fanIn = shape.length > 1 ? field * shape.at(-2) : (shape[0] ?? 1);
        const fanOut = shape.length > 1 ? field * shape.at(-1) : (shape[0] ?? 1);
        const limit = Math.sqrt(6 / Math.max(1, fanIn + fanOut));
        const values = new Float64Array(sizeOf(shape));
        for (let i = 0; i < values.length; i++) {
            values[i] = (random.uniform() * 2 - 1) * limit;
        }
        return values;
    }
}
