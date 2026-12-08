// Initializers whose spread follows the size of the kernel: VarianceScaling (Keras's), and its
// presets GlorotUniform, GlorotNormal, HeNormal, HeUniform, LecunNormal and LecunUniform.
// HeNormal stays a normal distribution that is not truncated, as before, so that the starting
// weights of Dense and the convolutions, which start with it, do not change; the other normal
// presets are truncated, as Keras's are.

import { sizeOf } from "../core/graph/shape.js";
import { TRUNCATED, truncatedNormal } from "./distributions.js";
import { Initializer } from "./initializer.js";

const MODES = ["fanIn", "fanOut", "fanAvg"];
const DISTRIBUTIONS = ["truncatedNormal", "untruncatedNormal", "uniform"];

/**
 * The fans of a kernel, as Keras's compute_fans: { fanIn, fanOut }. A kernel [inputs, outputs]
 * has those; one of more dimensions, [..., inputs, outputs] (a convolution's [height, width, in,
 * out]), has them times the product of the others; one of one dimension has it as both, and a
 * scalar 1.
 */
export function fansOf(shape) {
    if (shape.length === 0) {
        return { "fanIn": 1, "fanOut": 1 };
    }
    if (shape.length === 1) {
        return { "fanIn": shape[0], "fanOut": shape[0] };
    }
    const field = sizeOf(shape.slice(0, -2));
    return { "fanIn": field * shape.at(-2), "fanOut": field * shape.at(-1) };
}

// What VarianceScaling and its presets share: a variance of scale / n, n the fans of the mode.
// (The presets do not extend VarianceScaling, which would give them its options.)
class Scaling extends Initializer {
    constructor(options, { scale, mode, distribution }) {
        super(options);
        this.scale = scale;
        this.mode = mode;
        this.distribution = distribution;
    }

    initialize(shape, random) {
        const { fanIn, fanOut } = fansOf(shape);
        const n = Math.max(1, this.mode === "fanIn" ? fanIn : this.mode === "fanOut" ? fanOut : (fanIn + fanOut) / 2);
        const values = new Float64Array(sizeOf(shape));
        if (this.distribution === "uniform") {
            const limit = Math.sqrt(3 * this.scale / n);
            for (let i = 0; i < values.length; i++) {
                values[i] = (random.uniform() * 2 - 1) * limit;
            }
        } else if (this.distribution === "untruncatedNormal") {
            const deviation = Math.sqrt(this.scale / n);
            for (let i = 0; i < values.length; i++) {
                values[i] = random.normal() * deviation;
            }
        } else {
            const deviation = Math.sqrt(this.scale / n) / TRUNCATED;
            for (let i = 0; i < values.length; i++) {
                values[i] = truncatedNormal(random) * deviation;
            }
        }
        return values;
    }
}

/**
 * Keras's VarianceScaling: values of variance scale / n, where n is the kernel's fan in, its fan
 * out or their average (`mode`), from a truncated normal distribution (cut at two deviations,
 * and widened so that its values keep that variance), a normal one or a uniform one, between
 * ±√(3 · scale / n) (`distribution`).
 */
export class VarianceScaling extends Scaling {
    static className = "VarianceScaling";
    static options = ["scale", "mode", "distribution"];

    /**
     * @param options the initializer options, and
     * - scale: above 0. Default 1.
     * - mode: "fanIn", "fanOut" or "fanAvg". Default "fanIn".
     * - distribution: "truncatedNormal", "untruncatedNormal" or "uniform". Default "truncatedNormal".
     */
    constructor(options = {}) {
        // Keras's defaults where an option is not given (undefined; null is refused below).
        const given = (name, fallback) => (options?.[name] === undefined ? fallback : options[name]);
        super(options, { "scale": given("scale", 1), "mode": given("mode", "fanIn"), "distribution": given("distribution", "truncatedNormal") });
        if (typeof this.scale !== "number" || !Number.isFinite(this.scale) || !(this.scale > 0)) {
            throw new TypeError(`VarianceScaling needs a finite number "scale" above 0, but got ${String(this.scale)}.`);
        }
        for (const [name, allowed] of [["mode", MODES], ["distribution", DISTRIBUTIONS]]) {
            if (!allowed.includes(this[name])) {
                throw new TypeError(`VarianceScaling's "${name}" is one of ${allowed.map((each) => `"${each}"`).join(", ")}, but got ${JSON.stringify(this[name])}.`);
            }
        }
    }
}

/**
 * Uniform between -limit and limit, with limit = sqrt(6 / (fanIn + fanOut)) (Glorot & Bengio
 * 2010): keeps the size of activations and gradients steady through layers without relu. The
 * default of MultiHeadAttention's projections, and of a Dense layer in Keras. As in Keras, a
 * kernel [inputs, outputs] has those fans, and a convolution kernel [height, width, in, out] has
 * them times height * width. VarianceScaling with scale 1, "fanAvg", "uniform".
 */
export class GlorotUniform extends Scaling {
    static className = "GlorotUniform";
    static options = [];

    constructor(options = {}) {
        super(options, { "scale": 1, "mode": "fanAvg", "distribution": "uniform" });
    }
}

/** Truncated normal with deviation sqrt(2 / (fanIn + fanOut)): VarianceScaling with scale 1, "fanAvg". */
export class GlorotNormal extends Scaling {
    static className = "GlorotNormal";
    static options = [];

    constructor(options = {}) {
        super(options, { "scale": 1, "mode": "fanAvg", "distribution": "truncatedNormal" });
    }
}

/**
 * Normal distribution with standard deviation sqrt(2 / fanIn), where fanIn is the number of
 * inputs that feed one output (He et al. 2015). Keeps the size of activations steady through
 * layers that use relu. Not truncated, unlike Keras's: VarianceScaling with scale 2, "fanIn",
 * "untruncatedNormal".
 */
export class HeNormal extends Scaling {
    static className = "HeNormal";
    static options = [];

    constructor(options = {}) {
        super(options, { "scale": 2, "mode": "fanIn", "distribution": "untruncatedNormal" });
    }
}

/** Uniform between ±sqrt(6 / fanIn), for layers with relu: VarianceScaling with scale 2, "fanIn", "uniform". */
export class HeUniform extends Scaling {
    static className = "HeUniform";
    static options = [];

    constructor(options = {}) {
        super(options, { "scale": 2, "mode": "fanIn", "distribution": "uniform" });
    }
}

/** Truncated normal with deviation sqrt(1 / fanIn) (LeCun 1998), for selu: VarianceScaling with scale 1, "fanIn". */
export class LecunNormal extends Scaling {
    static className = "LecunNormal";
    static options = [];

    constructor(options = {}) {
        super(options, { "scale": 1, "mode": "fanIn", "distribution": "truncatedNormal" });
    }
}

/** Uniform between ±sqrt(3 / fanIn): VarianceScaling with scale 1, "fanIn", "uniform". */
export class LecunUniform extends Scaling {
    static className = "LecunUniform";
    static options = [];

    constructor(options = {}) {
        super(options, { "scale": 1, "mode": "fanIn", "distribution": "uniform" });
    }
}
