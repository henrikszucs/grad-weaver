// The pooling layers over windows: the largest value (MaxPooling1D, 2D and 3D) or the mean
// (AveragePooling1D, 2D and 3D) of each window of a sequence, an image or a volume, for each
// channel. Each is one op, maxPool or avgPool (ops/definitions/composite/pool.js), whose padding
// of numbers and ceilMode are PyTorch's padding and ceil_mode, and an average's countPadding
// PyTorch's count_include_pad.

import { windowAxes } from "../../ops/definitions/composite/pool-windows.js";
import { paddingOf, requireSpatial, sizesOf } from "../spatial.js";
import { Layer } from "../layer.js";
import { requireBoolean } from "../options.js";

class Pooling extends Layer {
    static inputCount = 1;
    // What every pooling layer takes; each declares its own name, spatial axes and op.
    static options = ["poolSize", "strides", "padding", "ceilMode"];
    static rank = 2;

    /**
     * @param options the layer options, and
     * - poolSize: the window, a number or one per spatial axis. Default 2.
     * - strides:  the step between two windows, a number or one per spatial axis. Default: the
     *             window, so that windows do not overlap.
     * - padding:  "valid" (the default: windows inside the input, a rest at the end left out),
     *             "same" (windows also around the input, ceil(size / stride) of them along each
     *             axis; the positions outside never count), or the padding before and after each
     *             axis, as ZeroPadding's (a number for every side, as PyTorch's), each side
     *             smaller than the window
     * - ceilMode: default false. True keeps a last window that only partly fits, where it starts
     *             inside the input or its padding before, as PyTorch's ceil_mode.
     */
    constructor(options = {}) {
        super(options);
        const { rank } = this.constructor;
        const { poolSize = 2, strides = null, padding = "valid", ceilMode = false } = options;
        this.poolSize = sizesOf(poolSize, "poolSize", this.name, rank);
        this.strides = strides === null ? [...this.poolSize] : sizesOf(strides, "strides", this.name, rank);
        this.padding = paddingOf(padding, this.name, rank, ["valid", "same"]);
        // Every window then holds a position of the input (PyTorch asks for at most half of it).
        if (Array.isArray(this.padding) && this.padding.some((pair, axis) => pair.some((side) => side >= this.poolSize[axis]))) {
            const pairs = this.padding.map((pair) => `[${pair.join(", ")}]`).join(", ");
            throw new TypeError(`Layer "${this.name}": its padding [${pairs}] must be smaller than "poolSize" [${this.poolSize.join(", ")}] on each side.`);
        }
        this.ceilMode = requireBoolean(this, "ceilMode", ceilMode);
    }

    // The op's settings after its window and strides: its padding, pads and ceilMode.
    settings() {
        const pairs = Array.isArray(this.padding);
        return [pairs ? "valid" : this.padding, pairs ? this.padding.flat() : null, this.ceilMode];
    }

    call([x], ops) {
        const { rank, op } = this.constructor;
        requireSpatial(this, x.shape.slice(1), rank);
        const [padding, pads, ceilMode] = this.settings();
        if (windowAxes(x.shape, this.poolSize, this.strides, padding, pads, ceilMode).some(({ out }) => out < 1)) {
            const padded = pads === null ? "" : " with its padding";
            throw new RangeError(`Layer "${this.name}" has a window of ${this.poolSize.join(" x ")}, larger than its input ${x.shape.slice(1, rank + 1).join(" x ")}${padded}: give it padding "same", or a smaller window.`);
        }
        return ops[op](x, this.poolSize, this.strides, padding, pads, ceilMode, ...this.counting());
    }

    // What an average adds to the op's settings.
    counting() {
        return [];
    }
}

// The averages, which take one option more.
class Averaging extends Pooling {
    static options = ["countPadding"];

    /**
     * @param options the options of Pooling (above), and
     * - countPadding: default false: each window's mean is over its positions inside the input,
     *                 as Keras's and TensorFlow's. True counts the padding too, as PyTorch's
     *                 count_include_pad (but not the positions past it that ceilMode reaches).
     */
    constructor(options = {}) {
        super(options);
        this.countPadding = requireBoolean(this, "countPadding", options.countPadding ?? false);
    }

    counting() {
        return [this.countPadding];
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

// The mean of each window and channel, over the window's positions inside the input (and its
// padding, with countPadding).
export class AveragePooling1D extends Averaging {
    static typeName = "averagePooling1d";
    static className = "AveragePooling1D";
    static options = [];
    static rank = 1;
    static op = "avgPool";
}

export class AveragePooling2D extends Averaging {
    static typeName = "averagePooling2d";
    static className = "AveragePooling2D";
    static options = [];
    static rank = 2;
    static op = "avgPool";
}

export class AveragePooling3D extends Averaging {
    static typeName = "averagePooling3d";
    static className = "AveragePooling3D";
    static options = [];
    static rank = 3;
    static op = "avgPool";
}
