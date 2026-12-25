// Where each weight of a model of the zoo is in PyTorch's state_dict, and in which layout: to
// compare a training step's changes, which the PyTorch side writes by PyTorch's keys
// (python/zoo.py). The zoo's models name their layers as PyTorch's modules (the plan's decision
// 2), so a weight "<layer>/<variable>" is PyTorch's "<layer>.<name>", in the layout importWeights()
// converts from (src/model/import/pytorch.js), turned into ours here.

import { permute } from "../../../src/model/import/convert.js";

// Each kind of variable's name in PyTorch's modules.
const NAMES = { "kernel": "weight", "bias": "bias", "gamma": "weight", "beta": "bias", "movingMean": "running_mean", "movingVariance": "running_var", "embeddings": "weight", "scale": "weight", "positions": "weight", "token": "weight", "att_src": "att_src", "att_dst": "att_dst" };

// The layers whose kernel is a Linear's [out, in] or a convolution's [out, in, ...size] (a
// transposed one's [in, out, ...size], which comes to the same: ours is [...size, out, in]).
const KERNELS = new Set(["dense", "conv1d", "conv2d", "conv3d", "conv1dTranspose", "conv2dTranspose", "conv3dTranspose"]);

// A depthwise convolution's kernel: PyTorch's [channels · multiplier, 1, ...size] is [channels,
// multiplier, ...size] (its outputs channel by channel), ours [...size, channels, multiplier].
const DEPTHWISE = new Set(["depthwiseConv1d", "depthwiseConv2d"]);

// The axes of PyTorch's kernel in our order: axis i of ours is axis order[i] of PyTorch's.
const kernelOrder = (rank) => (rank === 2 ? [1, 0] : [...Array.from({ "length": rank - 2 }, (_, axis) => axis + 2), 1, 0]);

// MultiHeadAttention's projections, as nn.MultiheadAttention holds them: query, key and value the
// thirds of in_proj_weight [3 · E, E] (transposed) and of in_proj_bias, output out_proj's.
const ATTENTION = { "query": 0, "key": 1, "value": 2 };

// The recurrent layers' gates: ours, in Keras's order, are PyTorch's (GRU's r, z, n are our z, r, n).
const GATES = { "lstm": [0, 1, 2, 3], "gru": [1, 0, 2], "simpleRnn": [0] };

// A recurrent layer's weight: its kernels from PyTorch's [gates · units, inputs] (transposed, the
// gates reordered); its bias from the input's bias and the state's, its two rows (an LSTM's with
// recurrentBias, a GRU's with resetAfter, as the zoo's ports have them).
function recurrentKeyOf(layer, variable, type) {
    const order = GATES[type];
    if (variable === "bias") {
        return { "key": [`${layer}.bias_ih_l0`, `${layer}.bias_hh_l0`], "kernel": ["gateVectors", order] };
    }
    return { "key": `${layer}.${variable === "kernel" ? "weight_ih_l0" : "weight_hh_l0"}`, "kernel": ["gates", order] };
}

// The layers whose weight may be a parameter of no module, at the layer's own key.
const PARAMETERS = new Set(["layerScale", "classToken", "positionEmbedding"]);

// GroupQueryAttention's projections, as Llama's attention holds them, Linear modules of their own
// (and MultiHeadAttention's, as transformers' newer models hold them).
const GROUPED = { "query": "q_proj", "key": "k_proj", "value": "v_proj", "output": "o_proj" };

/**
 * The key of our weight `name` ("<layer>/<variable>", an attention's "<layer>/<projection>/
 * <variable>") in PyTorch's state_dict, and how its values there become ours: { key, kernel },
 * `kernel` "kernel", "depthwise", "rows" (the first of a longer table's), ["third", i, bias]
 * (a third of attention's projections), ["columns", i, bias] (a third of GPT-2's c_attn's
 * columns), ["gates", order] and ["gateVectors", order] (a recurrent layer's, its gates
 * reordered), or false (as it is); `key` a list of keys where the weight is several of PyTorch's
 * tensors, one after another (a GRU's two biases). `types` maps each layer's name to its type
 * (summary()); `has(key)` says whether PyTorch's side has a key, which tells a
 * MultiHeadAttention's three layouts apart (transformers' q_proj, k_proj, v_proj and o_proj,
 * GPT-2's c_attn and c_proj, or nn.MultiheadAttention's in_proj); `conv1d`, importWeights()'s
 * option, the Dense layers whose kernels are GPT-2's Conv1D [in, out], as ours (true: all).
 */
export function pytorchKeyOf(name, types, has = () => false, conv1d = false) {
    const parts = name.split("/");
    const module = parts.slice(0, -2).join("/");
    const type = parts.length >= 3 ? types.get(module) : undefined;
    if (type === "groupQueryAttention" || (type === "multiHeadAttention" && has(`${module}.q_proj.weight`))) {
        const [projection, variable] = parts.slice(-2);
        return { "key": `${module}.${GROUPED[projection]}.${NAMES[variable]}`, "kernel": variable === "kernel" && "kernel" };
    }
    if (type === "multiHeadAttention" && has(`${module}.c_attn.weight`)) {
        const [projection, variable] = parts.slice(-2);
        if (projection === "output") {
            return { "key": `${module}.c_proj.${NAMES[variable]}`, "kernel": false };
        }
        return { "key": `${module}.c_attn.${NAMES[variable]}`, "kernel": ["columns", ATTENTION[projection], variable === "bias"] };
    }
    if (type === "multiHeadAttention") {
        const [projection, variable] = parts.slice(-2);
        if (projection === "output") {
            return { "key": `${module}.out_proj.${variable === "kernel" ? "weight" : "bias"}`, "kernel": variable === "kernel" && "kernel" };
        }
        return { "key": `${module}.in_proj_${variable === "kernel" ? "weight" : "bias"}`, "kernel": ["third", ATTENTION[projection], variable === "bias"] };
    }
    const cut = name.lastIndexOf("/");
    const [layer, variable] = [name.slice(0, cut), name.slice(cut + 1)];
    const own = types.get(layer);
    if (Object.hasOwn(GATES, own)) {
        return recurrentKeyOf(layer, variable, own);
    }
    // A parameter of no module (ConvNeXt's layer scale, ViT's class token and positions) is at its
    // layer's own key, as published, where PyTorch's side has it: its axes of 1 do not move a value.
    if (PARAMETERS.has(own) && has(layer)) {
        return { "key": layer, "kernel": own === "positionEmbedding" ? "rows" : false };
    }
    if (!Object.hasOwn(NAMES, variable) || own === undefined) {
        throw new Error(`The zoo's layout knows no weight "${variable}" of a layer of type ${own} (${name}).`);
    }
    const fromConv1d = own === "dense" && (conv1d === true || (Array.isArray(conv1d) && conv1d.includes(layer)));
    const kernel = variable === "kernel" && !fromConv1d ? (KERNELS.has(own) && "kernel") || (DEPTHWISE.has(own) && "depthwise") || false : false;
    return { "key": `${layer}.${NAMES[variable]}`, "kernel": own === "positionEmbedding" ? "rows" : kernel };
}

/**
 * The values of `tensor` (PyTorch's, its values a Float64Array) in the layout of our weight of
 * `shape`, as importWeights() converts them, by `kernel` (pytorchKeyOf()'s).
 */
export function inOurLayout({ values, shape }, ourShape, kernel) {
    const size = ourShape.reduce((product, length) => product * length, 1);
    let result = values;
    if (kernel === "depthwise") {
        const rank = ourShape.length;
        const split = [ourShape[rank - 2], ourShape[rank - 1], ...shape.slice(2)];
        result = permute(values, split, [...Array.from({ "length": rank - 2 }, (_, axis) => axis + 2), 0, 1]);
    } else if (kernel === "kernel") {
        result = permute(values, shape, kernelOrder(shape.length));
    } else if (kernel === "rows") {
        result = values.subarray(0, size);
    } else if (Array.isArray(kernel) && kernel[0] === "gates") {
        // PyTorch's [gates · units, inputs] to our [inputs, gates · units], gate by gate.
        const order = kernel[1];
        const [inputs, columns] = ourShape;
        const units = columns / order.length;
        result = new Float64Array(size);
        order.forEach((from, gate) => {
            for (let unit = 0; unit < units; unit++) {
                for (let input = 0; input < inputs; input++) {
                    result[input * columns + gate * units + unit] = values[(from * units + unit) * inputs + input];
                }
            }
        });
    } else if (Array.isArray(kernel) && kernel[0] === "gateVectors") {
        // Vectors of gates · units one after another, each's gates reordered.
        const order = kernel[1];
        const length = ourShape.at(-1);
        const units = length / order.length;
        result = new Float64Array(size);
        for (let vector = 0; vector < size / length; vector++) {
            order.forEach((from, gate) => {
                result.set(values.subarray(vector * length + from * units, vector * length + (from + 1) * units), vector * length + gate * units);
            });
        }
    } else if (Array.isArray(kernel) && kernel[0] === "columns") {
        // GPT-2's c_attn [in, 3 · E]: a third of its columns, as they are (of its bias, a third).
        const [, third, bias] = kernel;
        if (bias) {
            result = values.subarray(third * size, (third + 1) * size);
        } else {
            const [inputs, width] = ourShape;
            result = new Float64Array(size);
            for (let row = 0; row < inputs; row++) {
                result.set(values.subarray((row * 3 + third) * width, (row * 3 + third + 1) * width), row * width);
            }
        }
    } else if (Array.isArray(kernel)) {
        const [, third, bias] = kernel;
        const part = values.subarray(third * size, (third + 1) * size);
        result = bias ? part : permute(part, [ourShape[1], ourShape[0]], [1, 0]);
    }
    if (result.length !== size) {
        throw new Error(`PyTorch's tensor of shape [${shape}] does not fit our weight of shape [${ourShape}].`);
    }
    return result;
}
