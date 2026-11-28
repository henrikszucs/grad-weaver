// What the layers on images (Conv2D and the pooling layers) share: sizes given as one number
// or as [height, width], and the check that an input is an image, channels last.

import { formatShape } from "../core/graph/shape.js";

// A size given as one number for both axes, or as [height, width].
export function pairOf(value, name, layer) {
    const pair = typeof value === "number" ? [value, value] : value;
    if (!Array.isArray(pair) || pair.length !== 2 || !pair.every((size) => Number.isInteger(size) && size >= 1)) {
        throw new TypeError(`Layer "${layer}": "${name}" must be a whole number of at least 1, or two of them as [height, width].`);
    }
    return [...pair];
}

// An image input: [batch, height, width, channels].
export function requireImage(layer, shape) {
    if (shape.length !== 3) {
        throw new RangeError(`Layer "${layer.name}" needs images of shape [height, width, channels] (channels last), but got ${formatShape(shape)}.`);
    }
}
