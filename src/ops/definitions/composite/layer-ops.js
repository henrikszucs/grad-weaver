// Layers in one op, composite (see index.js): what a Dense or Conv2D layer computes, as one op
// that a backend can run in one pass over its result: the bias and the activation are applied
// as the result is stored. Layers emit the ops these are made of; rewrite rules (ops/rewrites.js)
// put these into compiled steps where a backend has a kernel for them, so saved models never
// hold them.

import { formatShape } from "../../../core/graph/shape.js";
import { defineOp, getOp } from "../../registry.js";
import { CONVOLUTION_ATTRS } from "../conv.js";
import { ACCUMULATE } from "../linalg.js";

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
            // A Dense layer's kernel is one matrix, applied to the last axis of x.
            if (product === "matmul" && kernel.length !== 2) {
                throw new RangeError(`${name} takes a kernel of two dimensions, [inputs, units], but got ${formatShape(kernel)}.`);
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
    "attrs": { ...layerAttrs, ...ACCUMULATE },
    "args": ["activation", "accumulate"],
    ...layerOp("dense", "matmul", ["accumulate"]),
    "decompose": (ops, [x, kernel, bias], { activation, accumulate }) => activated(ops, ops.add(ops.matmul(x, kernel, accumulate), bias), activation)
});

// activation(conv2d(x, kernel) + bias): a Conv2D layer, with conv2d's attributes.
defineOp({
    "name": "conv2dBias",
    "inputs": ["x", "kernel", "bias"],
    "attrs": { ...layerAttrs, ...CONVOLUTION_ATTRS, ...ACCUMULATE },
    "args": ["strides", "padding", "activation", "dilations", "groups", "pads", "accumulate"],
    ...layerOp("conv2dBias", "conv2d", ["strides", "padding", "dilations", "groups", "pads", "accumulate"]),
    "decompose": (ops, [x, kernel, bias], { strides, padding, activation, dilations, groups, pads, accumulate }) => activated(ops, ops.add(ops.conv2d(x, kernel, strides, padding, dilations, groups, pads, accumulate), bias), activation)
});
