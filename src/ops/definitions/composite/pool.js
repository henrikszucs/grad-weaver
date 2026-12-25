// Pooling, composite (see index.js): maxPool and avgPool, the largest value or the mean of each
// window of x [batch, ...sizes, channels], for each channel, along one, two or three spatial axes
// (a sequence, an image, a volume). The windows move by `strides` (default: the window, so that
// they tile), and "same" padding puts them where a convolution's kernel goes (conv-shapes.js),
// the result then having ceil(size / stride) positions along each axis; `pads` place them as
// PyTorch's padding does, and `ceilMode` keeps a last window that only partly fits, as PyTorch's
// ceil_mode.
//
// Each spatial axis becomes two, the windows and their positions (pool-windows.js), which a
// reduction then combines. Max pooling fills the padding with the dtype's lowest value, so that
// it never counts. Average pooling divides each window's sum by the number of its positions
// inside x, as TensorFlow and Keras do, or with `countPadding` inside x and its padding, as
// PyTorch's count_include_pad. The gradients go through the decomposition: reduceMax's (values
// that tie share it, the padding too where nothing inside is above it), reduceMean's or the
// division's, then the windows' slices back to x.

import { isBatch } from "../../../core/graph/batch.js";
import { formatShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { checkPadding } from "../conv-shapes.js";
import { inDType, real, realOf } from "../rules.js";
import { lowestOf, windowAxes, windowCounts, windowsOf } from "./pool-windows.js";

const ATTRS = {
    // The size of a window along each spatial axis.
    "window": { "type": "ints" },
    // The step between two windows along each spatial axis; null: the window's sizes.
    "strides": { "type": "ints", "default": null },
    // "valid": windows inside x, which drop a rest at the end; "same": windows padded around x.
    "padding": { "type": "string", "default": "valid" },
    // The padding before and after each spatial axis in order, in place of what `padding` gives;
    // null: `padding` decides.
    "pads": { "type": "ints", "default": null },
    // True: a last window that only partly fits is kept where it starts inside x or its padding
    // before, as PyTorch's ceil_mode.
    "ceilMode": { "type": "bool", "default": false }
};
const ARGS = ["window", "strides", "padding", "pads", "ceilMode"];
const AXES = { 1: "steps", 2: "height, width", 3: "depth, height, width" };
const ALONG = { 1: "one axis", 2: "two axes", 3: "three axes" };
const PADS = { 1: "[before, after]", 2: "[top, bottom, left, right]", 3: "[front, back, top, bottom, left, right]" };

/**
 * The checked settings of a pooling of x (a shape): its window, its strides, and where the
 * windows go along each axis ({ out, before, after }).
 */
function settingsOf(op, x, { window, strides, padding, pads = null, ceilMode = false }) {
    const rank = window.length;
    if (rank < 1 || rank > 3 || window.some((size) => size < 1)) {
        throw new RangeError(`"${op}" needs a window of one to three sizes of at least 1, one for each spatial axis, but got [${window.join(", ")}].`);
    }
    const steps = strides ?? window;
    if (steps.length !== rank || steps.some((stride) => stride < 1)) {
        throw new RangeError(`"${op}" needs a stride of at least 1 for each axis of its window [${window.join(", ")}], but got [${steps.join(", ")}].`);
    }
    checkPadding(op, padding);
    if (pads !== null && (pads.length !== 2 * rank || pads.some((pad) => pad < 0))) {
        throw new RangeError(`"${op}" with a window along ${ALONG[rank]} takes pads of at least 0, ${PADS[rank]}, but got [${pads.join(", ")}].`);
    }
    if (x.length !== rank + 2 || x.slice(1).some(isBatch)) {
        throw new RangeError(`"${op}" with a window along ${ALONG[rank]} needs [batch, ${AXES[rank]}, channels], but got ${formatShape(x)}.`);
    }
    const axes = windowAxes(x, window, steps, padding, pads, ceilMode);
    if (axes.some(({ out }) => out < 1)) {
        const padded = pads !== null ? ` with the pads [${pads.join(", ")}]` : padding === "valid" ? " without padding" : "";
        throw new RangeError(`"${op}": a ${window.join(" x ")} window does not fit ${formatShape(x)}${padded}.`);
    }
    // A window wholly in the padding would have no value to pool: its first and last positions
    // must reach x.
    const empty = axes.findIndex(({ out, before }, axis) => before >= window[axis] || (out - 1) * steps[axis] - before >= x[axis + 1]);
    if (empty >= 0) {
        throw new RangeError(`"${op}": with the pads [${(pads ?? []).join(", ")}], a window along axis ${empty + 1} of ${formatShape(x)} holds no position of it; each side's padding must be smaller than the window.`);
    }
    return { window, "strides": steps, axes };
}

const shapeOf = (op) => ([x], attrs) => [x[0], ...settingsOf(op, x, attrs).axes.map(({ out }) => out), x.at(-1)];

// The largest value of each window and channel, as reduceMax finds it (NaN if there is one).
defineOp({
    "name": "maxPool",
    "inputs": ["x"],
    "attrs": ATTRS,
    "args": ARGS,
    "shape": shapeOf("maxPool"),
    "dtype": ([x]) => x,
    "decompose": (ops, [x], attrs) => {
        const { window, strides, axes } = settingsOf("maxPool", x.shape, attrs);
        const { windows, reduced } = windowsOf(ops, x, window, strides, axes, lowestOf(x.dtype));
        return ops.reduceMax(windows, reduced);
    },
    // One op (pool-grad.js), whose decomposition is what autodiff made of this one's.
    "grad": (ops, [x], [y], [g], attrs) => [ops.maxPoolGrad(x, y, g, attrs.window, attrs.strides, attrs.padding, attrs.pads, attrs.ceilMode)]
});

/**
 * The mean of each window and channel, as a float (reduceMean's dtype). Where every window is
 * divided by its size, reduceMean of the windows, so that windows that tile give what reduceMean
 * gives. Otherwise the windows of x, in float32 (float64 for float64), are summed and divided by
 * the number of positions each has inside x (or with `countPadding` inside x and its padding),
 * then rounded to the result's dtype.
 */
defineOp({
    "name": "avgPool",
    "inputs": ["x"],
    "attrs": {
        ...ATTRS,
        // True: the padding counts in each window's mean, as PyTorch's count_include_pad (but
        // not the positions past it that a last window of ceilMode reaches); false: only the
        // positions inside x, as TensorFlow's and Keras's.
        "countPadding": { "type": "bool", "default": false }
    },
    "args": [...ARGS, "countPadding"],
    "shape": shapeOf("avgPool"),
    "dtype": realOf,
    "decompose": (ops, [x], attrs) => {
        const { window, strides, axes } = settingsOf("avgPool", x.shape, attrs);
        const counts = windowCounts(x.shape, window, strides, axes, attrs.countPadding);
        if (counts === null) {
            const { windows, reduced } = windowsOf(ops, x, window, strides, axes, 0);
            return ops.reduceMean(windows, reduced);
        }
        const compute = x.dtype === "float64" ? "float64" : "float32";
        const { windows, reduced } = windowsOf(ops, inDType(ops, x, compute), window, strides, axes, 0);
        const means = ops.div(ops.reduceSum(windows, reduced), ops.constant(counts, [1, ...axes.map(({ out }) => out), 1], compute));
        return inDType(ops, means, real(x.dtype));
    }
});
