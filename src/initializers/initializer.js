// The initializers' base, and those that need no random numbers: Zeros, Ones, Constant.
// Initializers run on the CPU in doubles with a seeded generator, so starting weights do not
// depend on the device a model runs on; a model file holds none of them.

import { sizeOf } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { requireClassOptions } from "../core/options.js";

// The elements that one fill() is given.
const CHUNK = 2 ** 22;

// `count` doubles of `value`, filled a part at a time: Float64Array's fill() leaves an array of
// 2^28 elements or more (2 GiB) as it was, zeros, without an error, in V8 15.9 (Chromium and
// Edge 159; not Node 26's V8 14.6, Firefox 162 or WebKit 27.2), so that a weight of that size
// started from zeros there. A part at a time fills it in every engine.
function filled(count, value) {
    const values = new Float64Array(count);
    for (let start = 0; start < count; start += CHUNK) {
        values.fill(value, start, Math.min(count, start + CHUNK));
    }
    return values;
}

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

/**
 * A finite number option of an initializer, or its default where it is not given (undefined; null
 * is refused); a TypeError that names it otherwise.
 */
export function finiteOption(options, name, fallback, type, { atLeast = -Infinity } = {}) {
    const value = options[name] === undefined ? fallback : options[name];
    if (typeof value !== "number" || !Number.isFinite(value) || value < atLeast) {
        const range = atLeast === -Infinity ? "" : ` of ${atLeast} or more`;
        throw new TypeError(`${type} needs a finite number "${name}"${range}, but got ${String(value)}.`);
    }
    return value;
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
        return filled(sizeOf(shape), 1);
    }
}

/** Every value the same: `value`, default 0 (Keras's Constant). */
export class Constant extends Initializer {
    static className = "Constant";
    static options = ["value"];

    /**
     * @param options the initializer options, and
     * - value: every starting value. Default 0.
     */
    constructor(options = {}) {
        super(options);
        this.value = finiteOption(options, "value", 0, "Constant");
    }

    initialize(shape) {
        return filled(sizeOf(shape), this.value);
    }
}
