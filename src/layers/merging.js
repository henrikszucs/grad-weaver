// The merging layers: Add, Subtract, Multiply, Average, Maximum and Minimum, element by element,
// Concatenate, which joins its inputs along an axis, and Dot, the dot product of two inputs along
// an axis. Inputs broadcast against each other as the ops do (NumPy's rules), and their dtypes
// promote.

import { inDType } from "../activations/shared.js";
import { getDType, promote } from "../core/dtype/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape, normalizeAxis, sizeOf } from "../core/graph/shape.js";
import { Layer } from "./layer.js";
import { toUnitLength } from "./normalization/index.js";
import { requireBoolean, requireInteger, requireStepsApart } from "./options.js";

// The smallest length that Dot's `normalize` divides by: Keras's epsilon, as its Dot has it (and
// as the loss CosineSimilarity has it).
const EPSILON = 1e-7;

// The inputs of a layer that merges two or more.
function twoOrMore(layer, inputs, verb) {
    if (inputs.length < 2) {
        throw new RangeError(`Layer "${layer.name}" ${verb} two or more inputs, but ${inputs.length} is connected to it.`);
    }
    return inputs;
}

/**
 * Adds up its inputs (two or more), element by element: x + layer(x) for a residual connection,
 * as a Transformer block has around its attention and its feed-forward layers. The inputs
 * broadcast against each other as add does (NumPy's rules), and their dtypes promote.
 */
export class Add extends Layer {
    static typeName = "add";
    static stepwise = true;
    static className = "Add";
    static options = [];

    call(inputs, ops) {
        return twoOrMore(this, inputs, "adds up").reduce((sum, input) => ops.add(sum, input));
    }
}

/**
 * Joins its inputs along an axis (by default the last), counting the batch dimension as axis
 * 0, which cannot be joined. The inputs must agree on every other dimension. Inputs of
 * different dtypes are converted to one that holds them all.
 */
export class Concatenate extends Layer {
    static typeName = "concatenate";
    static className = "Concatenate";
    static options = ["axis"];

    /**
     * @param options the layer options, and
     * - axis: default -1
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1 } = options;
        this.axis = requireInteger(this, "axis", axis);
    }

    // Step by step where its axes leave the steps alone (see Layer.decode()).
    decode(inputs, ops, context) {
        requireStepsApart(this, this.axis, inputs[0].shape.length);
        return this.call(inputs, ops, context);
    }

    call(inputs, ops) {
        const dtype = twoOrMore(this, inputs, "joins").map((input) => input.dtype).reduce((a, b) => promote(a, b));
        return ops.concat(inputs.map((input) => inDType(ops, input, dtype)), this.axis);
    }
}

/** The first input minus the second, element by element. */
export class Subtract extends Layer {
    static typeName = "subtract";
    static stepwise = true;
    static className = "Subtract";
    static options = [];
    static inputCount = 2;

    call([a, b], ops) {
        return ops.sub(a, b);
    }
}

/** The product of two or more inputs, element by element, as a gate multiplies. */
export class Multiply extends Layer {
    static typeName = "multiply";
    static stepwise = true;
    static className = "Multiply";
    static options = [];

    call(inputs, ops) {
        return twoOrMore(this, inputs, "multiplies").reduce((product, input) => ops.mul(product, input));
    }
}

/**
 * The mean of two or more inputs, element by element: their sum, in order, divided by their
 * number. The mean of integers is a float32: each integer or bool input is cast before the sum,
 * which in a narrow integer would wrap (two uint8 values 200 and 100 would give 22, as they do in
 * Keras on TensorFlow, where the sum is taken first).
 */
export class Average extends Layer {
    static typeName = "average";
    static stepwise = true;
    static className = "Average";
    static options = [];

    call(inputs, ops) {
        const floats = twoOrMore(this, inputs, "averages").map((input) => (getDType(input.dtype).kind === "float" ? input : ops.cast(input, "float32")));
        return ops.div(floats.reduce((total, input) => ops.add(total, input)), inputs.length);
    }
}

/** The largest of two or more inputs, element by element (NaN if one is NaN). */
export class Maximum extends Layer {
    static typeName = "maximum";
    static stepwise = true;
    static className = "Maximum";
    static options = [];

    call(inputs, ops) {
        return twoOrMore(this, inputs, "compares").reduce((largest, input) => ops.maximum(largest, input));
    }
}

/** The smallest of two or more inputs, element by element (NaN if one is NaN). */
export class Minimum extends Layer {
    static typeName = "minimum";
    static stepwise = true;
    static className = "Minimum";
    static options = [];

    call(inputs, ops) {
        return twoOrMore(this, inputs, "compares").reduce((smallest, input) => ops.minimum(smallest, input));
    }
}

/**
 * For each sample, the dot product of two inputs along an axis of each (`axes`, counting the
 * batch dimension as axis 0; one number for both): the sum of their elements multiplied in pairs.
 * The result has the other axes of the first input, then those of the second: two inputs
 * [batch, n] give [batch, 1], and [batch, m, n] and [batch, n, k] with axes [2, 1] give
 * [batch, m, k], as Keras's Dot. With `normalize`, each input is first divided by its length
 * along its axis (at least 1e-7, as in Keras), which makes the result the cosine of the angle
 * between them.
 */
export class Dot extends Layer {
    static typeName = "dot";
    static className = "Dot";
    static options = ["axes", "normalize"];
    static inputCount = 2;

    /**
     * @param options the layer options, and
     * - axes:      the axis of the product, or one for each input
     * - normalize: true to divide each input by its length first. Default false.
     */
    constructor(options = {}) {
        super(options);
        const { axes, normalize = false } = options;
        const pair = Array.isArray(axes) ? axes : [axes, axes];
        if (pair.length !== 2 || !pair.every(Number.isInteger)) {
            throw new TypeError(`Layer "${this.name}": "axes" must be an integer, or an array of two.`);
        }
        this.axes = Array.isArray(axes) ? [...axes] : axes;
        this.normalize = requireBoolean(this, "normalize", normalize);
    }

    call([a, b], ops) {
        const pair = Array.isArray(this.axes) ? this.axes : [this.axes, this.axes];
        const [alongA, alongB] = [[a, pair[0]], [b, pair[1]]].map(([x, axis]) => {
            if (!isBatch(x.shape[0]) || x.shape.length < 2) {
                throw new RangeError(`Layer "${this.name}" needs inputs with the batch dimension first and at least one more, but got ${formatShape(x.shape)}.`);
            }
            const along = normalizeAxis(axis, x.shape.length);
            if (along === 0) {
                throw new RangeError(`Layer "${this.name}": "axes" cannot be the batch dimension.`);
            }
            return along;
        });
        if (a.shape[alongA] !== b.shape[alongB]) {
            throw new RangeError(`Layer "${this.name}" multiplies axis ${alongA} of ${formatShape(a.shape)} by axis ${alongB} of ${formatShape(b.shape)}, which differ in size.`);
        }
        const [x, y] = this.normalize ? [toUnitLength(ops, a, [alongA], EPSILON), toUnitLength(ops, b, [alongB], EPSILON)] : [a, b];
        const batch = a.shape[0];
        const restA = a.shape.slice(1).filter((_, index) => index + 1 !== alongA);
        const restB = b.shape.slice(1).filter((_, index) => index + 1 !== alongB);
        const size = a.shape[alongA];
        // The first input as [batch, rows, size], the second as [batch, size, columns]: a product
        // per sample.
        const moved = (value, order) => (order.every((axis, index) => axis === index) ? value : ops.transpose(value, order));
        const others = (rank, along) => Array.from({ "length": rank }, (_, axis) => axis).filter((axis) => axis !== 0 && axis !== along);
        const rows = ops.reshape(moved(x, [0, ...others(a.shape.length, alongA), alongA]), [batch, sizeOf(restA), size]);
        const columns = ops.reshape(moved(y, [0, alongB, ...others(b.shape.length, alongB)]), [batch, size, sizeOf(restB)]);
        const product = ops.matmul(rows, columns);
        const rest = [...restA, ...restB];
        return ops.reshape(product, [batch, ...(rest.length === 0 ? [1] : rest)]);
    }
}
