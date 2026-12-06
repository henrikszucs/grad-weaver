// The pooling layers: the largest value or the mean of each window of an image
// (MaxPooling2D, AveragePooling2D), or of the whole image (GlobalMaxPooling2D,
// GlobalAveragePooling2D).

import { pairOf, requireImage } from "./image.js";
import { Layer } from "./layer.js";

// Pooling over windows that do not overlap: the image is reshaped so that each window gets two
// axes of its own, which are then reduced. The height and width must be multiples of the window.
class Pooling2D extends Layer {
    static inputCount = 1;
    // What both pooling layers take; each declares its own name.
    static options = ["poolSize"];

    /**
     * @param options the layer options, and
     * - poolSize: the window, a number or [height, width]. Default 2. The window moves by its own
     *             size, so windows do not overlap.
     */
    constructor(options = {}) {
        super(options);
        this.poolSize = pairOf(options.poolSize ?? 2, "poolSize", this.name);
    }

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        const [batch, height, width, channels] = x.shape;
        const [down, across] = this.poolSize;
        if (height % down !== 0 || width % across !== 0) {
            throw new RangeError(`Layer "${this.name}" needs a height and width that are multiples of its window ${down} x ${across}, but the image is ${height} x ${width}. Windows that overlap or leave a rest are planned.`);
        }
        const windows = ops.reshape(x, [batch, height / down, down, width / across, across, channels]);
        return this.reduce(ops, windows, [2, 4]);
    }
}

// The largest value of each window and channel. Values that tie for the largest share its gradient.
export class MaxPooling2D extends Pooling2D {
    static typeName = "maxPooling2d";
    static className = "MaxPooling2D";
    static options = [];

    reduce(ops, windows, axes) {
        return ops.reduceMax(windows, axes);
    }
}

// The mean of each window and channel.
export class AveragePooling2D extends Pooling2D {
    static typeName = "averagePooling2d";
    static className = "AveragePooling2D";
    static options = [];

    reduce(ops, windows, axes) {
        return ops.reduceMean(windows, axes);
    }
}

// The mean of each channel over the whole image: [batch, height, width, channels] becomes
// [batch, channels].
export class GlobalAveragePooling2D extends Layer {
    static typeName = "globalAveragePooling2d";
    static className = "GlobalAveragePooling2D";
    static options = [];
    static inputCount = 1;

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        return ops.reduceMean(x, [1, 2]);
    }
}

// The largest value of each channel over the whole image: [batch, channels].
export class GlobalMaxPooling2D extends Layer {
    static typeName = "globalMaxPooling2d";
    static className = "GlobalMaxPooling2D";
    static options = [];
    static inputCount = 1;

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        return ops.reduceMax(x, [1, 2]);
    }
}
