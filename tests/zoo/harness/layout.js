// Where each weight of a model of the zoo is in PyTorch's state_dict, and in which layout: to
// compare a training step's changes, which the PyTorch side writes by PyTorch's keys
// (python/zoo.py). The zoo's models name their layers as PyTorch's modules (the plan's decision
// 2), so a weight "<layer>/<variable>" is PyTorch's "<layer>.<name>", in the layout importWeights()
// converts from (src/model/import/pytorch.js), turned into ours here.

import { permute } from "../../../src/model/import/convert.js";

// Each kind of variable's name in PyTorch's modules.
const NAMES = { "kernel": "weight", "bias": "bias", "gamma": "weight", "beta": "bias", "movingMean": "running_mean", "movingVariance": "running_var", "embeddings": "weight", "scale": "weight", "positions": "weight", "token": "weight" };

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

// GroupQueryAttention's projections, as Llama's attention holds them, Linear modules of their own
// (and MultiHeadAttention's, as transformers' newer models hold them).
const GROUPED = { "query": "q_proj", "key": "k_proj", "value": "v_proj", "output": "o_proj" };

/**
 * The key of our weight `name` ("<layer>/<variable>", an attention's "<layer>/<projection>/
 * <variable>") in PyTorch's state_dict, and how its values there become ours: { key, kernel },
 * `kernel` "kernel", "depthwise", "rows" (the first of a longer table's), ["third", i, bias]
 * (a third of attention's projections) or false (as it is). `types` maps each layer's name to its
 * type (summary()); `has(key)` says whether PyTorch's side has a key, which tells a
 * MultiHeadAttention's two layouts apart (transformers' q_proj, k_proj, v_proj and o_proj, or
 * nn.MultiheadAttention's in_proj).
 */
export function pytorchKeyOf(name, types, has = () => false) {
    const parts = name.split("/");
    const module = parts.slice(0, -2).join("/");
    const type = parts.length >= 3 ? types.get(module) : undefined;
    if (type === "groupQueryAttention" || (type === "multiHeadAttention" && has(`${module}.q_proj.weight`))) {
        const [projection, variable] = parts.slice(-2);
        return { "key": `${module}.${GROUPED[projection]}.${NAMES[variable]}`, "kernel": variable === "kernel" && "kernel" };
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
    if (!Object.hasOwn(NAMES, variable) || own === undefined) {
        throw new Error(`The zoo's layout knows no weight "${variable}" of a layer of type ${own} (${name}).`);
    }
    const kernel = variable === "kernel" ? (KERNELS.has(own) && "kernel") || (DEPTHWISE.has(own) && "depthwise") || false : false;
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
