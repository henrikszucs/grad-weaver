// Quantizing a trained model's weights for a smaller file (Model.export with { quantize }), as
// "Scaled quantization" in docs/plans/2026-11-27-core-architecture.md describes: symmetric, with
// one scale per channel of the last axis (a Dense layer's units, a Conv2D layer's filters), and
// int8 or int4 codes. In the saved graph, every read of such a weight becomes a dequantize of its
// codes and scale, so a loaded model calculates with the values the codes stand for. A model
// file holds a scaled weight (core/dtype/scaled.js) the same way, in its own dtype.

import { getDType, isScaledWeight } from "../core/dtype/index.js";
import { sizeOf } from "../core/graph/shape.js";
import { getReferenceKernel } from "../ops/reference/index.js";
import { getOp } from "../ops/registry.js";
import { moveDescription } from "./build/saved.js";

export const QUANTIZED_DTYPES = ["int8", "int4"];

// Where a matrix or kernel enters a product: op -> the positions of its inputs that are one.
const MATRIX_INPUTS = {
    "matmul": [0, 1], "matmulTransposed": [0, 1], "dense": [1], "gather": [0], "lstm": [1], "gru": [1],
    "conv2d": [1], "conv2dBias": [1], "conv2dTranspose": [1], "conv3d": [1], "conv3dTranspose": [1]
};
// Ops that hand a weight on as it is, in another shape or order.
const PASSED_ON = new Set(["reshape", "transpose"]);

/**
 * True if a variable of a saved graph is a matrix or a kernel: every read of it goes, as it is
 * or reshaped or transposed, into products, convolutions and lookups alone. A weight of two
 * dimensions that is added or multiplied element by element (a GRU's bias of two rows, a
 * normalization over several axes, PReLU's slopes) is none: its last axis is no channel that one
 * scale could serve.
 */
function isMatrix(data, name) {
    const users = new Map();
    data.nodes.forEach((node, index) => node.inputs.forEach(([source], position) => users.set(source, [...(users.get(source) ?? []), [index, position]])));
    const pending = data.nodes.flatMap((node, index) => (node.op === "read" && node.attrs.variable === name ? [index] : []));
    let products = 0;
    for (const source of pending) {
        for (const [index, position] of users.get(source) ?? []) {
            const { op } = data.nodes[index];
            if (PASSED_ON.has(op) && position === 0) {
                pending.push(index);
            } else if (Object.hasOwn(MATRIX_INPUTS, op) && MATRIX_INPUTS[op].includes(position)) {
                products++;
            } else {
                return false;
            }
        }
    }
    return products > 0;
}

// The names of the two variables that replace a weight.
export function quantizedNames(name) {
    return { "codes": `${name}/codes`, "scale": `${name}/scale` };
}

/**
 * The weights of a saved graph (see saveParts() in model/build/saved.js) that a file holds as
 * codes and scales: name -> the dtype of their codes.
 * - quantize: null, or the dtype that quantizing gives the weights it replaces: trainable
 *   variables of a native float dtype without masters, with two dimensions or more, which only
 *   products, convolutions and lookups read (isMatrix()), which nothing in the graph assigns,
 *   and whose replacements' names are free. Biases, normalization parameters, narrow weights
 *   and scaled weights (codes already) stay as they are.
 * - checkpoint: false for a model file, which holds the scaled weights so too, in their own
 *   dtype. Throws for one that cannot be held so: one the graph assigns, or whose replacements'
 *   names are taken. A checkpoint holds them by their masters.
 */
export function quantizedWeights(data, quantize, checkpoint) {
    const taken = new Set(data.variables.map(({ name }) => name));
    const assigned = new Set(data.nodes.filter((node) => node.op === "assign").map((node) => node.attrs.variable));
    const weights = new Map();
    for (const variable of data.variables) {
        const { name, shape, dtype, masterDType, trainable } = variable;
        const clash = Object.values(quantizedNames(name)).find((replacement) => taken.has(replacement));
        if (isScaledWeight(variable) && !checkpoint) {
            if (assigned.has(name) || clash !== undefined) {
                const why = clash === undefined ? "the model assigns it" : `the model has a variable "${clash}" already`;
                throw new Error(`export(): the scaled weight "${name}" cannot be saved as codes and scales, since ${why}. A checkpoint ({ optimizer: true }) saves it.`);
            }
            weights.set(name, dtype);
        } else if (quantize !== null && trainable && shape.length >= 2 && dtype === masterDType && getDType(dtype).kind === "float"
            && !getDType(dtype).packed && !assigned.has(name) && clash === undefined && isMatrix(data, name)) {
            weights.set(name, quantize);
        }
    }
    return weights;
}

/**
 * The saved graph and model description with `weights` (name -> the dtype of its codes)
 * quantized: each weight becomes two variables that are not trained, its codes (its shape) and
 * its scale (one per channel of the last axis, in the dtype the weight is kept in), and each read
 * of it becomes reads of the two and a dequantize, in the read's scope. A scaled weight's
 * fakeQuantize after a read is that dequantize. Node positions in the description are moved
 * along.
 */
export function quantizeGraph({ graph: data, model }, weights) {
    const variables = data.variables.flatMap((variable) => {
        const dtype = weights.get(variable.name);
        if (dtype === undefined) {
            return [variable];
        }
        const { codes, scale } = quantizedNames(variable.name);
        return [
            { "name": codes, "shape": [...variable.shape], dtype, "masterDType": dtype, "trainable": false },
            { "name": scale, "shape": [variable.shape.at(-1)], "dtype": variable.masterDType, "masterDType": variable.masterDType, "trainable": false }
        ];
    });
    const nodes = [];
    // old position -> new position
    const moved = [];
    // The positions of the reads replaced -> the dtype of their codes.
    const replaced = new Map();
    for (const [index, node] of data.nodes.entries()) {
        const source = node.inputs[0]?.[0];
        if (node.op === "read" && weights.has(node.attrs.variable)) {
            const { codes, scale } = quantizedNames(node.attrs.variable);
            const first = nodes.length;
            nodes.push(
                { ...node, "attrs": { ...node.attrs, "variable": codes } },
                { ...node, "attrs": { ...node.attrs, "variable": scale } },
                { "op": "dequantize", "version": getOp("dequantize").version, "inputs": [[first, 0], [first + 1, 0]], "attrs": {}, "scope": node.scope }
            );
            replaced.set(index, weights.get(node.attrs.variable));
        } else if (node.op === "fakeQuantize" && replaced.get(source) === node.attrs.dtype) {
            moved[index] = moved[source];
            continue;
        } else {
            nodes.push({ ...node, "inputs": node.inputs.map(([input, output]) => [moved[input], output]) });
        }
        moved[index] = nodes.length - 1;
    }
    return {
        "graph": { ...data, variables, nodes },
        "model": moveDescription(model, { "value": ([index, output]) => [moved[index], output], "position": (index) => moved[index] })
    };
}

/**
 * The codes and scales of a weight's values (in the typed array of `weightDType`): per channel
 * of the last axis, the scale is the largest magnitude over the largest code (127 for int8, 7
 * for int4), stored in the weight's dtype, or 1 for a channel of zeros; the codes are what the
 * quantize op gives (rounded half to even, saturated). NaN is left out of the largest magnitude
 * and gives the code 0.
 */
export function quantizeValues(values, shape, weightDType, dtype) {
    const channels = shape.at(-1);
    const largest = 2 ** (getDType(dtype).bits - 1) - 1;
    const magnitudes = new Float64Array(channels);
    for (let i = 0; i < values.length; i++) {
        const magnitude = Math.abs(values[i]);
        if (magnitude > magnitudes[i % channels]) {
            magnitudes[i % channels] = magnitude;
        }
    }
    const scale = new (getDType(weightDType).array)(channels);
    magnitudes.forEach((magnitude, channel) => {
        scale[channel] = magnitude / largest;
        if (!(scale[channel] > 0) || !Number.isFinite(scale[channel])) {
            scale[channel] = 1;
        }
    });
    const codes = getReferenceKernel("quantize")([
        { "data": values, shape, "dtype": weightDType },
        { "data": scale, "shape": [channels], "dtype": weightDType }
    ], { dtype }, { shape, dtype, "data": new (getDType(dtype).array)(sizeOf(shape)) });
    return { codes, scale };
}

/**
 * The values that a weight's codes and scales (quantizeValues()) stand for (dequantizeValues()),
 * in the typed array of `weightDType`, a native float. So they are fakeQuantize's result of the
 * values, bit for bit.
 */
export function scaledValues(values, shape, weightDType, dtype) {
    const { codes, scale } = quantizeValues(values, shape, weightDType, dtype);
    return dequantizeValues(codes, scale, weightDType);
}

/**
 * The values that codes and their scales (one per channel of the last axis, as quantizeValues()
 * makes them) stand for, in the typed array of `dtype`, a native float: each code times its
 * channel's scale, rounded once to that dtype, as the dequantize op calculates.
 */
export function dequantizeValues(codes, scale, dtype) {
    const channels = scale.length;
    return getDType(dtype).array.from(codes, (code, index) => code * scale[index % channels]);
}
