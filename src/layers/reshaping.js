// The reshaping layers: Reshape (a new shape for each sample), Permute (its axes in another
// order) and RepeatVector (a vector repeated into a sequence). They move values without
// calculating, with the reshape, transpose and broadcastTo ops.

import { isBatch } from "../core/graph/batch.js";
import { formatShape, sizeOf } from "../core/graph/shape.js";
import { Layer } from "./layer.js";

// The input's batch dimension, which these layers keep first.
function batchOf(layer, x) {
    if (!isBatch(x.shape[0])) {
        throw new RangeError(`Layer "${layer.name}" needs the batch dimension first, but got ${formatShape(x.shape)}.`);
    }
    return x.shape[0];
}

/**
 * Gives each sample a new shape with the same number of values: [batch, 784] to [batch, 28, 28, 1]
 * with `targetShape` [28, 28, 1]. One dimension of the target may be -1, worked out from the
 * others.
 */
export class Reshape extends Layer {
    static typeName = "reshape";
    static className = "Reshape";
    static options = ["targetShape"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - targetShape: the shape of a sample, without the batch dimension
     */
    constructor(options = {}) {
        super(options);
        const { targetShape } = options;
        const valid = Array.isArray(targetShape) && targetShape.every((size) => Number.isInteger(size) && (size >= 1 || size === -1));
        if (!valid || targetShape.filter((size) => size === -1).length > 1) {
            throw new TypeError(`Layer "${this.name}": "targetShape" must be an array of positive integers, one of which may be -1.`);
        }
        this.targetShape = [...targetShape];
    }

    call([x], ops) {
        const batch = batchOf(this, x);
        const size = sizeOf(x.shape.slice(1));
        const known = sizeOf(this.targetShape.filter((dimension) => dimension !== -1));
        const fits = this.targetShape.includes(-1) ? size % known === 0 : size === known;
        if (!fits) {
            throw new RangeError(`Layer "${this.name}" cannot give a sample of shape ${formatShape(x.shape.slice(1))} (${size} values) the shape ${formatShape(this.targetShape)}.`);
        }
        const shape = this.targetShape.map((dimension) => (dimension === -1 ? size / known : dimension));
        return ops.reshape(x, [batch, ...shape]);
    }
}

/**
 * Puts the axes of each sample in another order: `dims` is the new order of the axes after the
 * batch dimension, counting the batch dimension as axis 0, as in Keras. [2, 1] swaps the two axes
 * of [batch, steps, features], which gives [batch, features, steps].
 */
export class Permute extends Layer {
    static typeName = "permute";
    static className = "Permute";
    static options = ["dims"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - dims: each of the axes 1 to n once, in their new order
     */
    constructor(options = {}) {
        super(options);
        const { dims } = options;
        const sorted = Array.isArray(dims) ? [...dims].sort((a, b) => a - b) : [];
        if (sorted.length === 0 || !sorted.every((axis, index) => axis === index + 1)) {
            throw new TypeError(`Layer "${this.name}": "dims" must hold each of the axes 1 to n once (the batch dimension is axis 0), such as [2, 1].`);
        }
        this.dims = [...dims];
    }

    call([x], ops) {
        batchOf(this, x);
        if (this.dims.length !== x.shape.length - 1) {
            throw new RangeError(`Layer "${this.name}" orders ${this.dims.length} axes, but its input ${formatShape(x.shape)} has ${x.shape.length - 1} besides the batch.`);
        }
        return ops.transpose(x, [0, ...this.dims]);
    }
}

/**
 * Repeats each sample's vector `n` times: [batch, features] becomes [batch, n, features], as a
 * decoder that writes a sequence from one vector starts.
 */
export class RepeatVector extends Layer {
    static typeName = "repeatVector";
    static className = "RepeatVector";
    static options = ["n"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - n: how many times
     */
    constructor(options = {}) {
        super(options);
        const { n } = options;
        if (!Number.isInteger(n) || n < 1) {
            throw new TypeError(`Layer "${this.name}": "n" must be a positive integer.`);
        }
        this.n = n;
    }

    call([x], ops) {
        const batch = batchOf(this, x);
        if (x.shape.length !== 2) {
            throw new RangeError(`Layer "${this.name}" repeats vectors, [batch, features], but got ${formatShape(x.shape)}.`);
        }
        const features = x.shape[1];
        return ops.broadcastTo(ops.reshape(x, [batch, 1, features]), [batch, this.n, features]);
    }
}
