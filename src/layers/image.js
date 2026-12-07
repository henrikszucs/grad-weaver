// What the layers on sequences, images and volumes share (the convolution and pooling layers):
// sizes given as one number for every axis or as a list of one per axis, and the check that an
// input has the shape of its number of axes, channels last.

import { formatShape } from "../core/graph/shape.js";

// The axes a size lists, by their number.
const AXES = { 1: "[size]", 2: "[height, width]", 3: "[depth, height, width]" };
const COUNTS = { 1: "one", 2: "two", 3: "three" };

/**
 * Sizes along `rank` axes, given as one number for all of them or as a list of one per axis:
 * whole numbers of at least `least`.
 */
export function sizesOf(value, name, layer, rank, least = 1) {
    const sizes = typeof value === "number" ? new Array(rank).fill(value) : value;
    if (!Array.isArray(sizes) || sizes.length !== rank || !sizes.every((size) => Number.isInteger(size) && size >= least)) {
        throw new TypeError(`Layer "${layer}": "${name}" must be a whole number of at least ${least}, or ${COUNTS[rank]} of them as ${AXES[rank]}.`);
    }
    return [...sizes];
}

// A size given as one number for both axes, or as [height, width].
export function pairOf(value, name, layer) {
    return sizesOf(value, name, layer, 2);
}

// An image input: [batch, height, width, channels].
export function requireImage(layer, shape) {
    if (shape.length !== 3) {
        throw new RangeError(`Layer "${layer.name}" needs images of shape [height, width, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

// A sequence input: [batch, steps, channels].
export function requireSequence(layer, shape) {
    if (shape.length !== 2) {
        throw new RangeError(`Layer "${layer.name}" needs sequences of shape [steps, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

// A volume input: [batch, depth, height, width, channels] (a clip of frames, a scan).
export function requireVolume(layer, shape) {
    if (shape.length !== 4) {
        throw new RangeError(`Layer "${layer.name}" needs volumes of shape [depth, height, width, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

// An input of `rank` spatial axes and channels: a sequence, an image or a volume.
export function requireSpatial(layer, shape, rank) {
    [requireSequence, requireImage, requireVolume][rank - 1](layer, shape);
}
