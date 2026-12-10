// The pooling layers over windows: the largest value (MaxPooling1D, 2D and 3D) or the mean
// (AveragePooling1D, 2D and 3D) of each window of a sequence, an image or a volume, for each
// channel. Each is one op, maxPool or avgPool (ops/definitions/composite/pool.js).

import { requireSpatial, sizesOf } from "../spatial.js";
import { Layer } from "../layer.js";

class Pooling extends Layer {
    static inputCount = 1;
    // What every pooling layer takes; each declares its own name, spatial axes and op.
    static options = ["poolSize", "strides", "padding"];
    static rank = 2;

    /**
     * @param options the layer options, and
     * - poolSize: the window, a number or one per spatial axis. Default 2.
     * - strides:  the step between two windows, a number or one per spatial axis. Default: the
     *             window, so that windows do not overlap.
     * - padding:  "valid" (the default: windows inside the input, a rest at the end left out) or
     *             "same" (windows also around the input, ceil(size / stride) of them along each
     *             axis; the positions outside never count)
     */
    constructor(options = {}) {
        super(options);
        const { rank } = this.constructor;
        const { poolSize = 2, strides = null, padding = "valid" } = options;
        this.poolSize = sizesOf(poolSize, "poolSize", this.name, rank);
        this.strides = strides === null ? [...this.poolSize] : sizesOf(strides, "strides", this.name, rank);
        if (padding !== "valid" && padding !== "same") {
            throw new TypeError(`Layer "${this.name}": "padding" must be "valid" or "same".`);
        }
        this.padding = padding;
    }

    call([x], ops) {
        const { rank, op } = this.constructor;
        requireSpatial(this, x.shape.slice(1), rank);
        const fits = x.shape.slice(1, rank + 1).every((size, axis) => size >= this.poolSize[axis]);
        if (this.padding === "valid" && !fits) {
            throw new RangeError(`Layer "${this.name}" has a window of ${this.poolSize.join(" x ")}, larger than its input ${x.shape.slice(1, rank + 1).join(" x ")}: give it padding "same", or a smaller window.`);
        }
        return ops[op](x, this.poolSize, this.strides, this.padding);
    }
}

// The largest value of each window and channel: NaN if the window holds one. Values that tie for
// the largest share its gradient.
export class MaxPooling1D extends Pooling {
    static typeName = "maxPooling1d";
    static className = "MaxPooling1D";
    static options = [];
    static rank = 1;
    static op = "maxPool";
}

export class MaxPooling2D extends Pooling {
    static typeName = "maxPooling2d";
    static className = "MaxPooling2D";
    static options = [];
    static rank = 2;
    static op = "maxPool";
}

export class MaxPooling3D extends Pooling {
    static typeName = "maxPooling3d";
    static className = "MaxPooling3D";
    static options = [];
    static rank = 3;
    static op = "maxPool";
}

// The mean of each window and channel, over the window's positions inside the input.
export class AveragePooling1D extends Pooling {
    static typeName = "averagePooling1d";
    static className = "AveragePooling1D";
    static options = [];
    static rank = 1;
    static op = "avgPool";
}

export class AveragePooling2D extends Pooling {
    static typeName = "averagePooling2d";
    static className = "AveragePooling2D";
    static options = [];
    static rank = 2;
    static op = "avgPool";
}

export class AveragePooling3D extends Pooling {
    static typeName = "averagePooling3d";
    static className = "AveragePooling3D";
    static options = [];
    static rank = 3;
    static op = "avgPool";
}
