// Composite ops: each is defined by its decomposition into simpler ops, which is what it
// computes. A backend may run one with a kernel of its own, which must give what the
// decomposition gives (bit for bit on the "js" backend, within its precision on a GPU). Where
// no kernel can, the compiler replaces the op with its decomposition ("lowering", see
// core/compiler/program.js), and the interpreter always runs the decomposition.
//
// Their gradients use only their inputs and outputs, never values from inside the
// decomposition, so that a kernel can skip those values and the backward pass does not keep
// them. See "Op registry" in docs/plans/core-architecture.md.

import { getDType } from "../../core/dtype.js";
import { broadcastShapes, formatShape, normalizeAxes, normalizeAxis, sameShape } from "../../core/graph/shape.js";
import { defineOp, getOp } from "../registry.js";
import { reducedShape } from "./reduce.js";
import { keepReduced, real, reducedCount, unbroadcast } from "./rules.js";

const axisAttrs = { "axis": { "type": "int", "default": -1 } };

function alongAxis([x], { axis }) {
    normalizeAxis(axis, x.length);
    return x;
}

// The largest value along the axis, which softmax subtracts first: that changes nothing in the
// result but keeps exp() from overflowing, and needs no gradient.
const centred = (ops, x, axis) => ops.sub(x, ops.stopGradient(ops.reduceMax(x, [axis], true)));

// Probabilities along an axis: exp(x) divided by the sum of exp(x).
defineOp({
    "name": "softmax",
    "inputs": ["x"],
    "attrs": axisAttrs,
    "args": ["axis"],
    "shape": alongAxis,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x], { axis }) => {
        const exps = ops.exp(centred(ops, x, axis));
        return ops.div(exps, ops.reduceSum(exps, [axis], true));
    },
    // y (g - sum(g y)), from the output alone.
    "grad": (ops, [x], [y], [g], { axis }) => [ops.mul(y, ops.sub(g, ops.reduceSum(ops.mul(g, y), [axis], true)))]
});

// The log of softmax, calculated without taking the log of 0.
defineOp({
    "name": "logSoftmax",
    "inputs": ["x"],
    "attrs": axisAttrs,
    "args": ["axis"],
    "shape": alongAxis,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x], { axis }) => {
        const shifted = centred(ops, x, axis);
        return ops.sub(shifted, ops.log(ops.reduceSum(ops.exp(shifted), [axis], true)));
    },
    // g - softmax(x) sum(g), where softmax(x) = exp(y).
    "grad": (ops, [x], [y], [g], { axis }) => [ops.sub(g, ops.mul(ops.exp(y), ops.reduceSum(g, [axis], true)))]
});

// 1 / (1 + exp(-x)), written with exp(-|x|), which is at most 1: neither branch can overflow, so
// neither gives the gradient an Infinity or a NaN.
defineOp({
    "name": "sigmoid",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x]) => {
        const small = ops.exp(ops.neg(ops.abs(x)));
        const sum = ops.add(small, 1);
        return ops.select(ops.greater(x, 0), ops.div(1, sum), ops.div(small, sum));
    },
    // y (1 - y)
    "grad": (ops, [x], [y], [g]) => [ops.mul(g, ops.mul(y, ops.sub(1, y)))]
});

// The mean of the squared distances from the mean, over some axes: calculated in two passes,
// which stays accurate where the mean of the squares minus the square of the mean would cancel.
defineOp({
    "name": "variance",
    "inputs": ["x"],
    "attrs": { "axes": { "type": "ints", "default": null }, "keepDims": { "type": "bool", "default": false } },
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": ([x]) => real(x),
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
    let fits;
    try {
        fits = sameShape(broadcastShapes(x, shape), x);
    } catch {
        fits = false;
    }
    if (!fits) {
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

// --- Layers in one op ------------------------------------------------------------------------
//
// What a Dense or Conv2D layer computes, as one op that a backend can run in one pass over its
// result: the bias and the activation are applied as the result is stored. Layers emit the ops
// these are made of; rewrite rules (ops/rewrites.js) put these into compiled steps where a
// backend has a kernel for them, so saved models never hold them.

const ACTIVATIONS = ["linear", "relu"];

const layerAttrs = { "activation": { "type": "string", "default": "linear" } };

// The shape and dtype of the decomposition, from the rules of its ops.
function layerOp(name, product, attrNames) {
    const productAttrs = (attrs) => Object.fromEntries(attrNames.map((attr) => [attr, attrs[attr]]));
    return {
        "shape": ([x, kernel, bias], attrs) => {
            if (!ACTIVATIONS.includes(attrs.activation)) {
                throw new TypeError(`${name}: the activation must be "linear" or "relu", not "${attrs.activation}".`);
            }
            const shape = getOp(product).shape([x, kernel], productAttrs(attrs));
            if (bias.length !== 1 || bias[0] !== shape.at(-1)) {
                throw new RangeError(`${name} takes a bias of one value per unit, [${shape.at(-1)}], but got ${formatShape(bias)}.`);
            }
            return shape;
        },
        "dtype": ([x, kernel, bias], attrs) => {
            const sum = getOp("add").dtype([getOp(product).dtype([x, kernel], productAttrs(attrs)), bias], {});
            return attrs.activation === "relu" ? getOp("relu").dtype([sum], {}) : sum;
        }
    };
}

const activated = (ops, value, activation) => (activation === "relu" ? ops.relu(value) : value);

// activation(x * kernel + bias): a Dense layer.
defineOp({
    "name": "dense",
    "inputs": ["x", "kernel", "bias"],
    "attrs": layerAttrs,
    "args": ["activation"],
    ...layerOp("dense", "matmul", []),
    "decompose": (ops, [x, kernel, bias], { activation }) => activated(ops, ops.add(ops.matmul(x, kernel), bias), activation)
});

// activation(conv2d(x, kernel) + bias): a Conv2D layer.
defineOp({
    "name": "conv2dBias",
    "inputs": ["x", "kernel", "bias"],
    "attrs": { ...layerAttrs, "strides": { "type": "ints", "default": [1, 1] }, "padding": { "type": "string", "default": "valid" } },
    "args": ["strides", "padding", "activation"],
    ...layerOp("conv2dBias", "conv2d", ["strides", "padding"]),
    "decompose": (ops, [x, kernel, bias], { strides, padding, activation }) => activated(ops, ops.add(ops.conv2d(x, kernel, strides, padding), bias), activation)
});
