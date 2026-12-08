// Initializers of a distribution with given parameters: RandomUniform, RandomNormal and
// TruncatedNormal (Keras's, with its defaults). And the standard normal cut at two deviations,
// which TruncatedNormal and the truncated presets of VarianceScaling (scaling.js) draw.

import { sizeOf } from "../core/graph/shape.js";
import { finiteOption, Initializer } from "./initializer.js";

// The deviation of a standard normal distribution cut at ±2: a truncated normal of deviation d
// draws from the cut one times d / TRUNCATED, so that its values have the deviation d.
export const TRUNCATED = 0.87962566103423978;

/**
 * A number from the standard normal distribution cut at ±2: one more than two deviations from 0
 * is drawn again, as Keras's truncated normal does. How many numbers it takes from `random`
 * depends on the draws, which stay repeatable from the seed.
 */
export function truncatedNormal(random) {
    for (;;) {
        const value = random.normal();
        if (Math.abs(value) <= 2) {
            return value;
        }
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

// The options of the normal distributions: a mean, and a deviation.
function normalOptions(initializer, options, type) {
    initializer.mean = finiteOption(options, "mean", 0, type);
    initializer.stddev = finiteOption(options, "stddev", 0.05, type, { "atLeast": 0 });
}

/** Normal with mean `mean` and standard deviation `stddev`: by default 0 and 0.05, as Keras's. */
export class RandomNormal extends Initializer {
    static className = "RandomNormal";
    static options = ["mean", "stddev"];

    /**
     * @param options the initializer options, and
     * - mean: default 0.
     * - stddev: the standard deviation, 0 or more. Default 0.05.
     */
    constructor(options = {}) {
        super(options);
        normalOptions(this, options, "RandomNormal");
    }

    initialize(shape, random) {
        const values = new Float64Array(sizeOf(shape));
        for (let i = 0; i < values.length; i++) {
            values[i] = this.mean + random.normal() * this.stddev;
        }
        return values;
    }
}

/**
 * Normal with mean `mean` and standard deviation `stddev` (default 0 and 0.05, as Keras's), cut
 * at two deviations from the mean: a value beyond is drawn again. The values' own deviation is
 * then about 0.88 · stddev.
 */
export class TruncatedNormal extends Initializer {
    static className = "TruncatedNormal";
    static options = ["mean", "stddev"];

    /**
     * @param options the initializer options, and
     * - mean: default 0.
     * - stddev: the standard deviation before the cut, 0 or more. Default 0.05.
     */
    constructor(options = {}) {
        super(options);
        normalOptions(this, options, "TruncatedNormal");
    }

    initialize(shape, random) {
        const values = new Float64Array(sizeOf(shape));
        for (let i = 0; i < values.length; i++) {
            values[i] = this.mean + truncatedNormal(random) * this.stddev;
        }
        return values;
    }
}
