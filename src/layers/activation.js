// The activation layers: Activation (any activation, by name or as a function), ReLU with
// Keras's options, LeakyReLU, PReLU (whose slopes are trained), ELU and Softmax along an axis.
// They calculate on floats: an integer or bool input becomes float32 first, as the activations'
// does, and a float keeps its dtype.

import { resolve as resolveActivation } from "../activations/index.js";
import { getDType } from "../core/dtype/index.js";
import { normalizeAxis } from "../core/graph/shape.js";
import { Zeros } from "../initializers/index.js";
import { Layer, requireInitializer } from "./layer.js";

// `calculate(input)` on x in a float, the result in x's dtype if x is a float.
function onFloats(ops, x, calculate) {
    const input = getDType(x.dtype).kind === "float" ? x : ops.cast(x, "float32");
    const result = calculate(input);
    return result.dtype === input.dtype ? result : ops.cast(result, input.dtype);
}

// Checks an option that must be a number from 0 up (`finite`: and not Infinity).
function requireNotNegative(layer, option, value) {
    if (typeof value !== "number" || !(value >= 0) || !Number.isFinite(value)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a number from 0 up.`);
    }
    return value;
}

/** Applies an activation: a registered name, such as "tanh", or a function (x, ops) => value. */
export class Activation extends Layer {
    static typeName = "activation";
    static className = "Activation";
    static options = ["activation"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - activation: a registered name or a function (x, ops) => value
     */
    constructor(options = {}) {
        super(options);
        if (options.activation === undefined) {
            throw new TypeError(`Layer "${this.name}" needs an "activation": a name, such as "relu", or a function (x, ops) => value.`);
        }
        this.activation = resolveActivation(options.activation);
    }

    call([x], ops) {
        return this.activation(x, ops);
    }
}

/**
 * ReLU with Keras's options: x from `threshold` up, at most `maxValue`, and
 * negativeSlope · (x − threshold) below the threshold. Without them it is the relu op.
 */
export class ReLU extends Layer {
    static typeName = "relu";
    static className = "ReLU";
    static options = ["maxValue", "negativeSlope", "threshold"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - maxValue:      the largest result. Default: none.
     * - negativeSlope: the slope below the threshold. Default 0.
     * - threshold:     where the slope changes. Default 0.
     */
    constructor(options = {}) {
        super(options);
        const { maxValue = null, negativeSlope = 0, threshold = 0 } = options;
        this.maxValue = maxValue === null ? null : requireNotNegative(this, "maxValue", maxValue);
        this.negativeSlope = requireNotNegative(this, "negativeSlope", negativeSlope);
        if (typeof threshold !== "number" || !Number.isFinite(threshold)) {
            throw new TypeError(`Layer "${this.name}": "threshold" must be a finite number.`);
        }
        this.threshold = threshold;
    }

    call([x], ops) {
        return onFloats(ops, x, (input) => {
            const plain = this.negativeSlope === 0 && this.threshold === 0;
            // As the relu op, x < threshold ? below : x, so that NaN stays NaN; below the
            // threshold, the slope times the distance to it, or 0 (not -0) without a slope.
            const below = this.negativeSlope === 0 ? 0 : ops.mul(ops.sub(input, this.threshold), this.negativeSlope);
            const bent = plain ? ops.relu(input) : ops.select(ops.less(input, this.threshold), below, input);
            return this.maxValue === null ? bent : ops.minimum(bent, this.maxValue);
        });
    }
}

/** x where it is above 0, and negativeSlope · x elsewhere. */
export class LeakyReLU extends Layer {
    static typeName = "leakyRelu";
    static className = "LeakyReLU";
    static options = ["negativeSlope"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - negativeSlope: default 0.3, Keras's (the "leakyRelu" activation's is 0.2)
     */
    constructor(options = {}) {
        super(options);
        this.negativeSlope = requireNotNegative(this, "negativeSlope", options.negativeSlope ?? 0.3);
    }

    call([x], ops) {
        return onFloats(ops, x, (input) => ops.select(ops.greater(input, 0), input, ops.mul(input, this.negativeSlope)));
    }
}

/**
 * LeakyReLU whose slopes are trained: relu(x) − alpha · relu(−x), with one alpha per element of
 * a sample, or one shared along the axes in `sharedAxes` (counting the batch dimension as axis
 * 0): [1, 2] gives an image one slope per channel.
 */
export class PReLU extends Layer {
    static typeName = "prelu";
    static className = "PReLU";
    static options = ["alphaInitializer", "sharedAxes"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - alphaInitializer: default Zeros (it starts as ReLU)
     * - sharedAxes:       the axes that share a slope. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { alphaInitializer = new Zeros(), sharedAxes = [] } = options;
        requireInitializer(this, "alphaInitializer", alphaInitializer, "Zeros");
        const axes = Array.isArray(sharedAxes) ? sharedAxes : [sharedAxes];
        if (!axes.every((axis) => Number.isInteger(axis) && axis >= 1)) {
            throw new TypeError(`Layer "${this.name}": "sharedAxes" must be an axis or an array of axes, from 1 (the batch dimension is axis 0).`);
        }
        this.alphaInitializer = alphaInitializer;
        this.sharedAxes = [...axes];
    }

    build([inputShape]) {
        const outside = this.sharedAxes.find((axis) => axis > inputShape.length);
        if (outside !== undefined) {
            throw new RangeError(`Layer "${this.name}": "sharedAxes" names axis ${outside}, but its input has ${inputShape.length} besides the batch.`);
        }
        const shape = inputShape.map((size, index) => (this.sharedAxes.includes(index + 1) ? 1 : size));
        this.alpha = this.addVariable("alpha", shape, { "initializer": this.alphaInitializer });
    }

    call([x], ops) {
        return onFloats(ops, x, (input) => {
            const alpha = ops.read(this.alpha);
            const slopes = alpha.dtype === input.dtype ? alpha : ops.cast(alpha, input.dtype);
            return ops.add(ops.relu(input), ops.mul(ops.neg(slopes), ops.relu(ops.neg(input))));
        });
    }
}

/** x from 0 up, and alpha · (exp(x) − 1) below 0: a smooth curve down to −alpha. */
export class ELU extends Layer {
    static typeName = "elu";
    static className = "ELU";
    static options = ["alpha"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - alpha: default 1
     */
    constructor(options = {}) {
        super(options);
        const { alpha = 1 } = options;
        if (typeof alpha !== "number" || !Number.isFinite(alpha)) {
            throw new TypeError(`Layer "${this.name}": "alpha" must be a finite number.`);
        }
        this.alpha = alpha;
    }

    call([x], ops) {
        return onFloats(ops, x, (input) => ops.elu(input, this.alpha));
    }
}

/** Turns scores into probabilities that add up to 1 along an axis (by default the last). */
export class Softmax extends Layer {
    static typeName = "softmax";
    static className = "Softmax";
    static options = ["axis"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis: counting the batch dimension as axis 0. Default -1.
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1 } = options;
        if (!Number.isInteger(axis)) {
            throw new TypeError(`Layer "${this.name}": "axis" must be an integer.`);
        }
        this.axis = axis;
    }

    call([x], ops) {
        const along = normalizeAxis(this.axis, x.shape.length);
        if (along === 0) {
            throw new RangeError(`Layer "${this.name}": "axis" cannot be the batch dimension.`);
        }
        return onFloats(ops, x, (input) => ops.softmax(input, along));
    }
}
