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

// Orthonormal columns from the columns of `values` ([rows, columns], row by row, rows >= columns),
// in place: Gram-Schmidt, each column made orthogonal to those before it twice, which keeps them
// orthogonal to the last bits ("twice is enough"). That is the Q of the QR factorization whose R
// has a positive diagonal.
function orthonormalColumns(values, rows, columns) {
    const at = (row, column) => row * columns + column;
    for (let column = 0; column < columns; column++) {
        for (let pass = 0; pass < 2; pass++) {
            for (let before = 0; before < column; before++) {
                let dot = 0;
                for (let row = 0; row < rows; row++) {
                    dot += values[at(row, before)] * values[at(row, column)];
                }
                for (let row = 0; row < rows; row++) {
                    values[at(row, column)] -= dot * values[at(row, before)];
                }
            }
        }
        let squares = 0;
        for (let row = 0; row < rows; row++) {
            squares += values[at(row, column)] ** 2;
        }
        const length = Math.sqrt(squares);
        for (let row = 0; row < rows; row++) {
            values[at(row, column)] /= length;
        }
    }
    return values;
}

/**
 * A matrix whose rows or columns are orthonormal, times `gain` (Saxe et al. 2014): what the
 * recurrent kernels of recurrent layers start with, as in Keras, so that a state keeps its size
 * from step to step. Every dimension but the last counts as rows, the last as columns. As Keras
 * computes it: the Q of the QR factorization of normally distributed numbers, with R's diagonal
 * positive, transposed where there are fewer rows than columns (so the rows are orthonormal).
 */
export class Orthogonal extends Initializer {
    static className = "Orthogonal";
    static options = ["gain"];

    /**
     * @param options the initializer options, and
     * - gain: what the matrix is multiplied by. Default 1.
     */
    constructor(options = {}) {
        super(options);
        const { gain = 1 } = options;
        if (typeof gain !== "number" || !Number.isFinite(gain)) {
            throw new TypeError("Orthogonal needs a finite number \"gain\".");
        }
        this.gain = gain;
    }

    initialize(shape, random) {
        if (shape.length < 2) {
            throw new RangeError(`Orthogonal starts matrices, of at least two dimensions, but got a shape [${shape.join(", ")}].`);
        }
        const rows = sizeOf(shape.slice(0, -1));
        const columns = shape.at(-1);
        const [tall, narrow] = [Math.max(rows, columns), Math.min(rows, columns)];
        const normals = new Float64Array(tall * narrow);
        for (let i = 0; i < normals.length; i++) {
            normals[i] = random.normal();
        }
        const q = orthonormalColumns(normals, tall, narrow);
        const values = new Float64Array(rows * columns);
        for (let row = 0; row < rows; row++) {
            for (let column = 0; column < columns; column++) {
                // Q is [rows, columns] if there are as many rows or more; its transpose otherwise.
                values[row * columns + column] = (rows >= columns ? q[row * narrow + column] : q[column * narrow + row]) * this.gain;
            }
        }
        return values;
    }
}
