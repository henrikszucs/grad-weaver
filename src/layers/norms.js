// The normalizations by a length, which do not move the mean: RMSNormalization (divides by the
// root mean square, then scales by trained amounts) and UnitNormalization (divides by the length
// of the vector); and toUnitLength(), which Dot uses too.

import { Ones } from "../initializers/index.js";
import { Layer } from "./layer.js";
import { featureAxis, normalizable, parameterOf } from "./normalization.js";
import { requirePositive } from "./options.js";

// The smallest length that UnitNormalization divides by, as Keras's (its epsilon of 1e-12): a
// vector of zeros stays zeros, rather than becoming NaN.
const EPSILON = 1e-12;

// Checks a normalization's `axis` option: an axis, or a non-empty array of axes.
function requireAxis(layer, axis) {
    const axes = Array.isArray(axis) ? axis : [axis];
    if (axes.length === 0 || !axes.every(Number.isInteger)) {
        throw new TypeError(`Layer "${layer.name}": "axis" must be an integer or a non-empty array of integers.`);
    }
    return Array.isArray(axis) ? [...axis] : axis;
}

// The axes of `axis` in an input of `rank` dimensions, in order, none the batch dimension.
function axesOf(layer, axis, rank) {
    const axes = (Array.isArray(axis) ? axis : [axis]).map((each) => featureAxis(layer, each, rank));
    if (new Set(axes).size !== axes.length) {
        throw new RangeError(`Layer "${layer.name}": "axis" names the same axis twice.`);
    }
    return axes.sort((a, b) => a - b);
}

/**
 * x divided by its length (the square root of the sum of its squares) over `axes`, as Keras's
 * normalize: x times the smaller of 1 / length and 1 / epsilon, so that zeros stay zeros.
 * `epsilon` is the smallest length divided by: 1e-12 in Keras's UnitNormalization, and 1e-7
 * (Keras's own epsilon) in its Dot.
 */
export function toUnitLength(ops, x, axes, epsilon = EPSILON) {
    const inverse = ops.rsqrt(ops.reduceSum(ops.square(x), axes, true));
    return ops.mul(x, ops.minimum(inverse, 1 / epsilon));
}

/**
 * Divides each sample's features by their root mean square, over an axis or several (by default
 * the last), then scales each by a trained amount: x / sqrt(mean(x²) + epsilon) · scale. It does
 * not move the mean, which makes it cheaper than LayerNormalization.
 */
export class RMSNormalization extends Layer {
    static typeName = "rmsNormalization";
    static className = "RMSNormalization";
    static options = ["axis", "epsilon"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis:    the axis or axes, counting the batch dimension as axis 0. Default -1. The scale
     *            has one value per element of them.
     * - epsilon: added to the mean square. Default 1e-6.
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1, epsilon = 1e-6 } = options;
        this.epsilon = requirePositive(this, "epsilon", epsilon);
        this.axis = requireAxis(this, axis);
    }

    build([inputShape]) {
        const shape = axesOf(this, this.axis, inputShape.length + 1).map((axis) => inputShape[axis - 1]);
        this.scale = this.addVariable("scale", shape, { "initializer": new Ones() });
    }

    call([x], ops) {
        const input = normalizable(ops, x);
        const axes = axesOf(this, this.axis, x.shape.length);
        const kept = x.shape.slice(1).map((dimension, index) => (axes.includes(index + 1) ? dimension : 1));
        const meanSquare = ops.reduceMean(ops.square(input), axes, true);
        const normalized = ops.mul(input, ops.rsqrt(ops.add(meanSquare, this.epsilon)));
        return ops.mul(normalized, parameterOf(ops, this.scale, 1, input.dtype, kept));
    }
}

/**
 * Divides each sample's vector by its length, over an axis or several (by default the last), so
 * that its length becomes 1. It has no weights.
 */
export class UnitNormalization extends Layer {
    static typeName = "unitNormalization";
    static className = "UnitNormalization";
    static options = ["axis"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis: the axis or axes, counting the batch dimension as axis 0. Default -1.
     */
    constructor(options = {}) {
        super(options);
        this.axis = requireAxis(this, options.axis ?? -1);
    }

    call([x], ops) {
        return toUnitLength(ops, normalizable(ops, x), axesOf(this, this.axis, x.shape.length));
    }
}
