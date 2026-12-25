// The layers that scale: Resize (sequences, images and volumes scaled up or down with the filters
// of resample, to a size or by a factor) and SpaceToDepth and DepthToSpace (blocks of pixels as
// the channels of one, and back). Each is one op: resize, spaceToDepth, depthToSpace.

import { formatShape } from "../core/graph/shape.js";
import { METHODS } from "../ops/definitions/resample-taps.js";
import { requireImage, sizesOf } from "./spatial.js";
import { Layer } from "./layer.js";
import { requireBoolean } from "./options.js";

const isSize = (size) => Number.isInteger(size) && size >= 1;
const isScale = (scale) => typeof scale === "number" && Number.isFinite(scale) && scale > 0;

// Whether an option is one value for every spatial axis or a list of one per axis, each passing
// `fits`: of `rank` axes, or of one to three while the input is not known (the constructor).
function perAxis(value, fits, rank = null) {
    if (!Array.isArray(value)) {
        return fits(value);
    }
    return (rank === null ? value.length >= 1 && value.length <= 3 : value.length === rank) && value.every(fits);
}

// A factor along `rank` axes, given as one number for all of them or as a list of one per axis.
function scalesOf(value, layer, rank) {
    if (!perAxis(value, isScale, rank)) {
        throw new TypeError(`Layer "${layer}": "scale" must be a number above 0, or one per spatial axis.`);
    }
    return Array.isArray(value) ? [...value] : new Array(rank).fill(value);
}

/**
 * Scales sequences, images or volumes ([batch, ...axes, channels], 1 to 3 axes) to a size, up or
 * down, with one of resample's filters: in place of Keras's Resizing and UpSampling1D, 2D and
 * 3D, and of a layer for shrinking. Blur pooling is Resize with antialiasing.
 */
export class Resize extends Layer {
    static typeName = "resize";
    static className = "Resize";
    static options = ["size", "scale", "method", "antialias"];
    static inputCount = 1;

    /**
     * @param options the layer options, and either of
     * - size:      the result's size along each spatial axis: a number for all, or one per axis
     * - scale:     a factor per spatial axis (or one for all), any number above 0: the result's
     *              size is floor(size * scale), at least 1
     * and
     * - method:    "nearest", "linear" (the default; "bilinear"), "cubic" ("bicubic"),
     *              "lanczos3", "lanczos5" or "area"
     * - antialias: when shrinking, widen the filter so that every position counts. Default true.
     */
    constructor(options = {}) {
        super(options);
        const { size = null, scale = null, method = "linear", antialias = true } = options;
        if ((size === null) === (scale === null)) {
            throw new TypeError(`Layer "${this.name}" takes either "size" or "scale".`);
        }
        // What they are is checked here, where the layer is created; that there is one per axis of
        // the input, when it is known (call()).
        if (size !== null && !perAxis(size, isSize)) {
            throw new TypeError(`Layer "${this.name}": "size" must be a whole number of at least 1, or one per spatial axis.`);
        }
        if (scale !== null) {
            scalesOf(scale, this.name, null);
        }
        if (!METHODS.includes(method)) {
            throw new TypeError(`Layer "${this.name}": "method" must be one of ${METHODS.map((name) => `"${name}"`).join(", ")}.`);
        }
        this.size = Array.isArray(size) ? [...size] : size;
        this.scale = Array.isArray(scale) ? [...scale] : scale;
        this.method = method;
        this.antialias = requireBoolean(this, "antialias", antialias);
    }

    call([x], ops) {
        const rank = x.shape.length - 2;
        if (rank < 1 || rank > 3) {
            throw new RangeError(`Layer "${this.name}" scales sequences, images or volumes, channels last ([steps, channels] to [depth, height, width, channels]), but got ${formatShape(x.shape.slice(1))}.`);
        }
        const axes = x.shape.slice(1, rank + 1);
        const sizes = this.size !== null
            ? sizesOf(this.size, "size", this.name, rank)
            : scalesOf(this.scale, this.name, rank).map((scale, k) => Math.max(1, Math.floor(axes[k] * scale + 1e-9)));
        return ops.resize(x, sizes, this.method, this.antialias);
    }
}

// What SpaceToDepth and DepthToSpace share: the block size, and images.
class Blocks extends Layer {
    static options = ["blockSize"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - blockSize: the side of a block of pixels, a whole number of at least 1
     */
    constructor(options = {}) {
        super(options);
        const { blockSize } = options;
        if (!Number.isInteger(blockSize) || blockSize < 1) {
            throw new TypeError(`Layer "${this.name}": "blockSize" must be a whole number of at least 1.`);
        }
        this.blockSize = blockSize;
    }

    call([x], ops) {
        requireImage(this, x.shape.slice(1));
        return ops[this.constructor.op](x, this.blockSize);
    }
}

/**
 * Each block of blockSize x blockSize pixels of an image as the channels of one pixel, in
 * TensorFlow's order: [batch, height, width, channels] to [batch, height / b, width / b, b * b *
 * channels]. It shrinks an image and keeps every value.
 */
export class SpaceToDepth extends Blocks {
    static typeName = "spaceToDepth";
    static className = "SpaceToDepth";
    static options = [];
    static op = "spaceToDepth";
}

/** The channels of each pixel as a block of blockSize x blockSize pixels: SpaceToDepth undone. */
export class DepthToSpace extends Blocks {
    static typeName = "depthToSpace";
    static className = "DepthToSpace";
    static options = [];
    static op = "depthToSpace";
}
