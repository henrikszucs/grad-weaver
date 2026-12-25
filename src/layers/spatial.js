// What the layers on sequences, images and volumes share (the convolution, pooling, padding and
// cropping layers): sizes given as one number for every axis or as a list of one per axis; rows
// at the edges, [before, after] for each axis, given as ZeroPadding's and PyTorch's padding are;
// and the check that an input has the shape of its number of axes, channels last.

import { formatShape } from "../core/graph/shape.js";

// The axes a size lists, by their number.
const AXES = { 1: "[size]", 2: "[height, width]", 3: "[depth, height, width]" };
const COUNTS = { 1: "one", 2: "two", 3: "three" };
// The forms of rows at the edges, by the number of axes.
const BORDERS = { 1: "[before, after]", 2: "[height, width] or [[top, bottom], [left, right]]", 3: "[depth, height, width] or a pair [before, after] for each" };

// "a", "b" or "c".
export const choices = (names) => names.map((name) => `"${name}"`).join(", ").replace(/, ([^,]*)$/, " or $1");

/**
 * The rows before and after each of `rank` spatial axes, [[before, after], ...], or null where
 * `value` is none of the forms: one number for every side; one per axis, for both its sides (but
 * for one axis, where two numbers are [before, after], as in Keras); or a pair [before, after]
 * per axis.
 */
function bordersOf(value, rank) {
    const count = (n) => Number.isInteger(n) && n >= 0;
    let pairs = null;
    if (count(value)) {
        pairs = new Array(rank).fill([value, value]);
    } else if (Array.isArray(value) && rank === 1 && value.length === 2 && value.every(count)) {
        pairs = [value];
    } else if (Array.isArray(value) && value.length === rank) {
        pairs = value.map((item) => (count(item) ? [item, item] : item));
    }
    if (pairs === null || !pairs.every((pair) => Array.isArray(pair) && pair.length === 2 && pair.every(count))) {
        return null;
    }
    return pairs.map(([before, after]) => [before, after]);
}

/** The rows at the edges of `rank` axes that a layer's option `name` gives (bordersOf()), checked. */
export function requireBorders(value, name, layer, rank) {
    const pairs = bordersOf(value, rank);
    if (pairs === null) {
        throw new TypeError(`Layer "${layer}": "${name}" must be a whole number of at least 0, or ${BORDERS[rank]}.`);
    }
    return pairs;
}

/**
 * The padding of a convolution or a pooling of `rank` axes: one of the names it takes, or the rows
 * of zeros before and after each axis, [[before, after], ...], given as ZeroPadding's are (so a
 * number pads every side, as PyTorch's padding=1).
 */
export function paddingOf(value, layer, rank, names) {
    if (typeof value === "string" && names.includes(value)) {
        return value;
    }
    const pairs = typeof value === "string" ? null : bordersOf(value, rank);
    if (pairs === null) {
        throw new TypeError(`Layer "${layer}": "padding" must be ${choices(names)}, a whole number of at least 0, or ${BORDERS[rank]}.`);
    }
    return pairs;
}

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

// An image input: [batch, height, width, channels].
export function requireImage(layer, shape) {
    if (shape.length !== 3) {
        throw new RangeError(`Layer "${layer.name}" needs images of shape [height, width, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

// A sequence input: [batch, steps, channels].
function requireSequence(layer, shape) {
    if (shape.length !== 2) {
        throw new RangeError(`Layer "${layer.name}" needs sequences of shape [steps, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

// A volume input: [batch, depth, height, width, channels] (a clip of frames, a scan).
function requireVolume(layer, shape) {
    if (shape.length !== 4) {
        throw new RangeError(`Layer "${layer.name}" needs volumes of shape [depth, height, width, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}

// An input of `rank` spatial axes and channels: a sequence, an image or a volume.
export function requireSpatial(layer, shape, rank) {
    [requireSequence, requireImage, requireVolume][rank - 1](layer, shape);
}
