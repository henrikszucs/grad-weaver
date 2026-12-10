// The global pooling layers: the largest value (GlobalMaxPooling1D, 2D and 3D) or the mean
// (GlobalAveragePooling1D, 2D and 3D) of each channel over a whole sequence, image or volume,
// a reduction over its spatial axes: [batch, ...sizes, channels] becomes [batch, channels].

import { requireSpatial } from "../spatial.js";
import { Layer } from "../layer.js";
import { requireBoolean } from "../options.js";

class GlobalPooling extends Layer {
    static inputCount = 1;
    // What every global pooling layer takes; each declares its own name, spatial axes and
    // reduction.
    static options = ["keepDims"];
    static rank = 2;

    /**
     * @param options the layer options, and
     * - keepDims: true keeps the spatial axes, each of size 1: [batch, 1, ..., 1, channels].
     *             Default false.
     */
    constructor(options = {}) {
        super(options);
        this.keepDims = requireBoolean(this, "keepDims", options.keepDims ?? false);
    }

    call([x], ops) {
        const { rank, reduction } = this.constructor;
        requireSpatial(this, x.shape.slice(1), rank);
        return ops[reduction](x, Array.from({ "length": rank }, (_, axis) => axis + 1), this.keepDims);
    }
}

// The largest value of each channel: NaN if there is one. Values that tie share its gradient.
export class GlobalMaxPooling1D extends GlobalPooling {
    static typeName = "globalMaxPooling1d";
    static className = "GlobalMaxPooling1D";
    static options = [];
    static rank = 1;
    static reduction = "reduceMax";
}

export class GlobalMaxPooling2D extends GlobalPooling {
    static typeName = "globalMaxPooling2d";
    static className = "GlobalMaxPooling2D";
    static options = [];
    static rank = 2;
    static reduction = "reduceMax";
}

export class GlobalMaxPooling3D extends GlobalPooling {
    static typeName = "globalMaxPooling3d";
    static className = "GlobalMaxPooling3D";
    static options = [];
    static rank = 3;
    static reduction = "reduceMax";
}

// The mean of each channel.
export class GlobalAveragePooling1D extends GlobalPooling {
    static typeName = "globalAveragePooling1d";
    static className = "GlobalAveragePooling1D";
    static options = [];
    static rank = 1;
    static reduction = "reduceMean";
}

export class GlobalAveragePooling2D extends GlobalPooling {
    static typeName = "globalAveragePooling2d";
    static className = "GlobalAveragePooling2D";
    static options = [];
    static rank = 2;
    static reduction = "reduceMean";
}

export class GlobalAveragePooling3D extends GlobalPooling {
    static typeName = "globalAveragePooling3d";
    static className = "GlobalAveragePooling3D";
    static options = [];
    static rank = 3;
    static reduction = "reduceMean";
}
