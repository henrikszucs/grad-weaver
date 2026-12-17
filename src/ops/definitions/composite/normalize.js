// Composite ops (see index.js) of normalization: variance; normalize, the work of batch and
// layer normalization; normalizeWith, the same with statistics given; and normalizeGrad, its
// gradient with respect to x, with the checks that the last three share.

import { getDType } from "../../../core/dtype/index.js";
import { broadcastsTo, formatShape, normalizeAxes, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { REDUCTION_ATTRS, reducedShape } from "../reduce.js";
import { keepReduced, realOf, reducedCount, unbroadcast } from "../rules.js";

// The mean of the squared distances from the mean, over some axes: calculated in two passes,
// which stays accurate where the mean of the squares minus the square of the mean would cancel.
defineOp({
    "name": "variance",
    "inputs": ["x"],
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": realOf,
    "decompose": (ops, [x], { axes, keepDims }) => {
        const deviations = ops.sub(x, ops.reduceMean(x, axes, true));
        return ops.reduceMean(ops.mul(deviations, deviations), axes, keepDims);
    },
    // 2 (x - mean) / n, times the gradient.
    "grad": (ops, [x], outputs, [g], attrs) => {
        const deviations = ops.sub(x, ops.reduceMean(x, attrs.axes, true));
        return [ops.div(ops.mul(ops.mul(deviations, 2), keepReduced(ops, g, x, attrs)), reducedCount(ops, x, attrs.axes, g.dtype))];
    }
});

// Normalization works on the native floats: its epsilon and its statistics need a dtype that
// holds them, which a narrow float might round away. Layers cast to float32 first.
function requireNativeFloat(dtype, op) {
    const found = getDType(dtype);
    if (found.kind !== "float" || found.packed) {
        throw new TypeError(`${op} takes float16, float32 or float64, not ${dtype}. Cast to float32 first.`);
    }
}

// Something of the shape of x, or that broadcasts to it.
function requireBroadcast(op, name, shape, x) {
    if (!broadcastsTo(shape, x)) {
        throw new RangeError(`${op}: the ${name}, ${formatShape(shape)}, does not broadcast to the shape of x, ${formatShape(x)}.`);
    }
}

function requireSameDType(op, dtypes) {
    if (!dtypes.every((dtype) => dtype === dtypes[0])) {
        throw new TypeError(`${op} takes values of one dtype, but got ${dtypes.join(", ")}.`);
    }
}

const normalizeAttrs = {
    // The axes whose elements are normalized together: each group of x with the same index along
    // the other axes gets its own mean and variance.
    "axes": { "type": "ints" },
    // Added to the variance, so that a group whose elements are all equal is not divided by 0.
    "epsilon": { "type": "number", "default": 1e-3 }
};

function normalizeShape(op, names) {
    return ([x, ...others], { axes, epsilon }) => {
        normalizeAxes(axes, x.length);
        if (!(epsilon >= 0)) {
            throw new RangeError(`${op}: epsilon must be at least 0, not ${epsilon}.`);
        }
        others.forEach((shape, index) => requireBroadcast(op, names[index], shape, x));
        return x;
    };
}

// (x - mean) / sqrt(variance + epsilon), over the axes, then times `scale` plus `offset`, which
// broadcast to x: the work of batch and layer normalization.
defineOp({
    "name": "normalize",
    "inputs": ["x", "scale", "offset"],
    "attrs": normalizeAttrs,
    "args": ["axes", "epsilon"],
    "shape": normalizeShape("normalize", ["scale", "offset"]),
    "dtype": (dtypes) => {
        requireNativeFloat(dtypes[0], "normalize");
        requireSameDType("normalize", dtypes);
        return dtypes[0];
    },
    "decompose": (ops, [x, scale, offset], { axes, epsilon }) => {
        const deviations = ops.sub(x, ops.reduceMean(x, axes, true));
        const spread = ops.sqrt(ops.add(ops.reduceMean(ops.mul(deviations, deviations), axes, true), epsilon));
        return ops.add(ops.mul(ops.div(deviations, spread), scale), offset);
    },
    // The normalized x is calculated again where it is needed, from x and its statistics,
    // rather than kept from the forward pass: that is what makes the op cheap in memory. The
    // statistics are asked for as a layer asks for them (reduceMean and variance without kept
    // axes), so that the compiler merges them with the same work of the forward pass, where
    // BatchNormalization keeps running averages of them.
    "grad": (ops, [x, scale, offset], outputs, [g], { axes, epsilon }) => {
        const kept = (value) => keepReduced(ops, value, x, { axes, "keepDims": false });
        const mean = kept(ops.reduceMean(x, axes));
        const variance = kept(ops.variance(x, axes));
        const normalized = ops.div(ops.sub(x, mean), ops.sqrt(ops.add(variance, epsilon)));
        return [
            ops.normalizeGrad(x, scale, g, mean, variance, axes, epsilon),
            unbroadcast(ops, ops.mul(g, normalized), scale.shape),
            unbroadcast(ops, g, offset.shape)
        ];
    }
});

/**
 * normalizeWith's gradient with respect to x. Where the scale is one number a group (batch
 * normalization's, per channel), it is scale / sqrt(spread) * (g - sum(g) / n - y * sum(g * y) / n)
 * over each group of n elements, y the normalized x: the sums are those of the offset's and the
 * scale's gradients, which the compiler merges with them, and what is left is element-wise, which
 * a GPU computes in one pass where normalizeGrad took two (its own sums, then the gradient). y is
 * worked out again as (mean - x) * -1 / sqrt(spread), so that no value of the size of x is shared
 * with the sums', which the step would then keep. Elsewhere, normalizeGrad (with an epsilon of 0,
 * which adds nothing to the spread, which has its epsilon).
 */
function xGradient(ops, { x, scale, mean, spread, g, normalized, axes }) {
    const reduced = normalizeAxes(axes, x.shape.length);
    const lead = x.shape.length - scale.shape.length;
    if (!reduced.every((axis) => axis < lead || scale.shape[axis - lead] === 1)) {
        return ops.normalizeGrad(x, scale, g, mean, spread, axes, 0);
    }
    const count = reducedCount(ops, x, axes, g.dtype);
    const sumOf = (value) => ops.div(ops.reduceSum(value, axes, true), count);
    const reciprocal = ops.div(1, ops.sqrt(spread));
    const negated = ops.neg(reciprocal);
    const y = x.graph.recompute(() => ops.mul(ops.sub(mean, x), negated));
    return ops.mul(ops.mul(scale, reciprocal), ops.sub(ops.sub(g, sumOf(g)), ops.mul(y, sumOf(ops.mul(g, normalized)))));
}

// normalize, with the mean of x over the axes and its variance plus epsilon given (broadcast to
// x): (x - mean) / sqrt(spread) * scale + offset, what batch normalization does in training, which
// asks for the statistics anyway (its running averages). An element-wise op, which the generated
// kernels compute with the work around it (a ReLU), where a kernel of normalize reads x for its
// statistics again; and whose step inside, (x - mean) / sqrt(spread), is no value of the graph,
// so that its gradient, which works it out again, does not keep it from the forward pass. Given x's
// own statistics, it is normalize, bit for bit; its gradient is normalize's, the dependence of
// the statistics on x included (`axes`, the axes they are over), so none flows to them.
defineOp({
    "name": "normalizeWith",
    "inputs": ["x", "scale", "offset", "mean", "spread"],
    "attrs": { "axes": { "type": "ints" } },
    "args": ["axes"],
    "elementwise": true,
    "shape": ([x, ...others], { axes }) => {
        normalizeAxes(axes, x.length);
        others.forEach((shape, index) => requireBroadcast("normalizeWith", ["scale", "offset", "mean", "spread"][index], shape, x));
        return x;
    },
    "dtype": (dtypes) => {
        requireNativeFloat(dtypes[0], "normalizeWith");
        requireSameDType("normalizeWith", dtypes);
        return dtypes[0];
    },
    "decompose": (ops, [x, scale, offset, mean, spread]) => ops.add(ops.mul(ops.div(ops.sub(x, mean), ops.sqrt(spread)), scale), offset),
    "grad": (ops, [x, scale, offset, mean, spread], outputs, [g], { axes }) => {
        // Worked out again from x in the backward pass's kernels (on a GPU), not kept; what is one
        // value a group is not (it joins the other work of the groups).
        const deviation = ops.sqrt(spread);
        const normalized = x.graph.recompute(() => ops.div(ops.sub(x, mean), deviation));
        const scaleGradient = unbroadcast(ops, ops.mul(g, normalized), scale.shape);
        const offsetGradient = unbroadcast(ops, g, offset.shape);
        return [xGradient(ops, { x, scale, mean, spread, g, normalized, axes }), scaleGradient, offsetGradient, null, null];
    }
});

// The gradient of normalize with respect to x, given the gradient `g` of its result and the
// mean and variance of x over the axes (broadcast to x): with
// y = (x - mean) / sqrt(variance + epsilon) and h = g * scale, it is
// (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), the means over the axes. A
// kernel of its own needs no value of the size of x on the way. Differentiated through its
// decomposition (for second derivatives).
defineOp({
    "name": "normalizeGrad",
    "inputs": ["x", "scale", "gradient", "mean", "variance"],
    "attrs": normalizeAttrs,
    "args": ["axes", "epsilon"],
    "shape": (shapes, attrs) => {
        const [x, , gradient] = shapes;
        if (!sameShape(gradient, x)) {
            throw new RangeError(`normalizeGrad: the gradient, ${formatShape(gradient)}, must have the shape of x, ${formatShape(x)}.`);
        }
        return normalizeShape("normalizeGrad", ["scale", "gradient", "mean", "variance"])(shapes, attrs);
    },
    "dtype": (dtypes) => {
        requireNativeFloat(dtypes[0], "normalizeGrad");
        requireSameDType("normalizeGrad", dtypes);
        return dtypes[0];
    },
    "decompose": (ops, [x, scale, g, mean, variance], { axes, epsilon }) => {
        const reciprocal = ops.div(1, ops.sqrt(ops.add(variance, epsilon)));
        const normalized = ops.mul(ops.sub(x, mean), reciprocal);
        const h = ops.mul(g, scale);
        const meanH = ops.reduceMean(h, axes, true);
        const meanHY = ops.reduceMean(ops.mul(h, normalized), axes, true);
        return ops.mul(reciprocal, ops.sub(ops.sub(h, meanH), ops.mul(normalized, meanHY)));
    }
});
