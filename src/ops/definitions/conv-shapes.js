// The attributes and shape rules that the convolutions of two spatial axes (conv.js: images) and
// of three (composite/conv3d.js: volumes) share: where a convolution goes along each axis, and the
// checks of its settings, input, kernel and size, whose messages name the axes of each.

import { isBatch } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";

/**
 * The attributes of a convolution along `rank` spatial axes, [down, across] for an image and
 * [depth, down, across] for a volume:
 * - strides:   the step between two positions of the kernel along each axis;
 * - padding:   "valid": the kernel stays inside the input, which shrinks; "same": the input is
 *              padded with zeros so that, with strides of 1, the result has its size;
 * - pads:      the zeros before and after each axis ([top, bottom, left, right] for an image), in
 *              place of what `padding` gives; null: `padding` decides;
 * - dilations: the step between two taps of the kernel along each axis: 1 for neighbours;
 * - groups:    the runs the channels are split into, each convolved on its own.
 */
export function convolutionAttrs(rank) {
    return {
        "strides": { "type": "ints", "default": new Array(rank).fill(1) },
        "padding": { "type": "string", "default": "valid" },
        "pads": { "type": "ints", "default": null },
        "dilations": { "type": "ints", "default": new Array(rank).fill(1) },
        "groups": { "type": "int", "default": 1 }
    };
}

// The settings of a convolution in the order its ops take them, after their inputs.
export const SETTINGS = ["strides", "padding", "dilations", "groups", "pads"];

// The attributes of a node, as the arguments its gradients take after their inputs.
export const settingsOf = (attrs) => SETTINGS.map((name) => attrs[name]);

const PADDINGS = ["valid", "same"];

// Checks that `op` (a convolution or a pooling) takes the padding "valid" or "same".
export function checkPadding(op, padding) {
    if (!PADDINGS.includes(padding)) {
        throw new TypeError(`"${op}" takes the padding "valid" or "same", not "${padding}".`);
    }
}

// What each rank calls its values and axes, in messages.
const NAMES = {
    2: { "count": "two", "axes": "[down, across]", "pads": "[top, bottom, left, right]", "input": "image", "sizes": "[height, width]" },
    3: { "count": "three", "axes": "[depth, down, across]", "pads": "[front, back, top, bottom, left, right]", "input": "volume", "sizes": "[depth, height, width]" }
};

/**
 * Where a convolution goes along one axis: the size of its result, and the padding before the
 * first element and after the last. A kernel of `kernel` taps `dilation` apart spans
 * (kernel - 1) * dilation + 1 elements. `pads` is [before, after], or null for what `padding`
 * gives: "same" pads as TensorFlow and Keras do (the result has ceil(size / stride) positions,
 * and an odd total padding puts the extra zero after the input), "valid" not at all.
 */
export function convolved(size, kernel, stride, padding, dilation = 1, pads = null) {
    const span = (kernel - 1) * dilation + 1;
    if (pads !== null) {
        const [before, after] = pads;
        return { "out": Math.floor((size + before + after - span) / stride) + 1, before, after };
    }
    if (padding === "same") {
        const out = Math.ceil(size / stride);
        const total = Math.max((out - 1) * stride + span - size, 0);
        return { out, "before": Math.floor(total / 2), "after": total - Math.floor(total / 2) };
    }
    return { "out": Math.floor((size - span) / stride) + 1, "before": 0, "after": 0 };
}

// convolved() along each spatial axis of the `sizes` that a kernel of these sizes (its first
// entries) convolves with these attributes; `pads` holds [before, after] for each axis in order.
export function spatialAxes(sizes, kernel, { strides, padding, pads = null, dilations = null }) {
    return sizes.map((size, axis) => convolved(size, kernel[axis], strides[axis], padding, dilations === null ? 1 : dilations[axis], pads === null ? null : pads.slice(2 * axis, 2 * axis + 2)));
}

const atLeast = (values, rank, least) => values.length === rank && values.every((value) => value >= least);

export function checkSettings(op, { strides, padding, pads, dilations, groups }, rank) {
    const names = NAMES[rank];
    if (!atLeast(strides, rank, 1)) {
        throw new RangeError(`"${op}" needs ${names.count} strides of at least 1, ${names.axes}, but got [${strides.join(", ")}].`);
    }
    checkPadding(op, padding);
    if (pads !== null && !atLeast(pads, 2 * rank, 0)) {
        throw new RangeError(`"${op}" takes pads of at least 0, ${names.pads}, but got [${pads.join(", ")}].`);
    }
    if (!atLeast(dilations, rank, 1)) {
        throw new RangeError(`"${op}" needs ${names.count} dilations of at least 1, ${names.axes}, but got [${dilations.join(", ")}].`);
    }
    if (groups < 1) {
        throw new RangeError(`"${op}" needs at least 1 group, but got ${groups}.`);
    }
}

// An image [batch, height, width, channels] or a volume [batch, depth, height, width, channels]:
// the batch may be the batch dimension, the rest are sizes.
export function checkInput(op, shape, what, rank) {
    if (shape.length !== rank + 2 || shape.slice(1).some(isBatch)) {
        throw new RangeError(`"${op}" needs ${what} of shape [batch, ${NAMES[rank].sizes.slice(1, -1)}, channels], but got ${formatShape(shape)}.`);
    }
}

export function checkKernel(op, shape, rank) {
    if (shape.length !== rank + 2 || shape.some((dimension) => isBatch(dimension) || dimension < 1)) {
        throw new RangeError(`"${op}" needs a kernel of shape [${NAMES[rank].sizes.slice(1, -1)}, input channels / groups, output channels], but got ${formatShape(shape)}.`);
    }
}

export function checkSize(op, size, what, rank) {
    if (size.length !== rank || size.some((dimension) => dimension < 1)) {
        throw new RangeError(`"${op}" needs ${what}, ${NAMES[rank].sizes}, but got [${size.join(", ")}].`);
    }
}

// Channels that split into the groups.
export function checkGroups(op, channels, groups, what) {
    if (channels % groups !== 0) {
        throw new RangeError(`"${op}": ${what} ${channels} channels do not split into ${groups} groups.`);
    }
}

// The spatial sizes of a convolution's result, after checking that it has some: x is the input's
// shape, kernel the kernel's (or its spatial sizes).
export function resultOf(op, x, kernel, attrs, rank) {
    const sizes = x.slice(1, rank + 1);
    const axes = spatialAxes(sizes, kernel, attrs);
    if (axes.some(({ out }) => out < 1)) {
        const spans = sizes.map((_, axis) => (kernel[axis] - 1) * attrs.dilations[axis] + 1);
        const dilated = spans.some((span, axis) => span !== kernel[axis]) ? ` (spanning ${spans.join(" x ")} with its dilations)` : "";
        const padded = axes.some(({ before, after }) => before + after > 0) ? "with its padding" : "without padding";
        throw new RangeError(`"${op}": a ${kernel.slice(0, rank).join(" x ")} kernel${dilated} does not fit a ${sizes.join(" x ")} ${NAMES[rank].input} ${padded}.`);
    }
    return axes.map(({ out }) => out);
}
