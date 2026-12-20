// Where each weight of a model of the zoo is in PyTorch's state_dict, and in which layout: to
// compare a training step's changes, which the PyTorch side writes by PyTorch's keys
// (python/zoo.py). The zoo's models name their layers as PyTorch's modules (the plan's decision
// 2), so a weight "<layer>/<variable>" is PyTorch's "<layer>.<name>", in the layout importWeights()
// converts from (src/model/import/pytorch.js), turned into ours here.

import { permute } from "../../../src/model/import/convert.js";

// Each kind of variable's name in PyTorch's modules.
const NAMES = { "kernel": "weight", "bias": "bias", "gamma": "weight", "beta": "bias", "movingMean": "running_mean", "movingVariance": "running_var", "embeddings": "weight", "scale": "weight" };

// The layers whose kernel is a Linear's [out, in] or a convolution's [out, in, ...size] (a
// transposed one's [in, out, ...size], which comes to the same: ours is [...size, out, in]).
const KERNELS = new Set(["dense", "conv1d", "conv2d", "conv3d", "conv1dTranspose", "conv2dTranspose", "conv3dTranspose"]);

// The axes of PyTorch's kernel in our order: axis i of ours is axis order[i] of PyTorch's.
const kernelOrder = (rank) => (rank === 2 ? [1, 0] : [...Array.from({ "length": rank - 2 }, (_, axis) => axis + 2), 1, 0]);

// A depthwise convolution's kernel: PyTorch's [channels · multiplier, 1, ...size] is [channels,
// multiplier, ...size] (its outputs channel by channel), ours [...size, channels, multiplier].
const DEPTHWISE = new Set(["depthwiseConv1d", "depthwiseConv2d"]);

/**
 * The key of our weight `name` ("<layer>/<variable>") in PyTorch's state_dict, and whether its
 * values there are a kernel in PyTorch's layout: { key, kernel }. `types` maps each layer's name
 * to its type (summary()).
 */
export function pytorchKeyOf(name, types) {
    const cut = name.lastIndexOf("/");
    const [layer, variable] = [name.slice(0, cut), name.slice(cut + 1)];
    const type = types.get(layer);
    if (!Object.hasOwn(NAMES, variable) || type === undefined) {
        throw new Error(`The zoo's layout knows no weight "${variable}" of a layer of type ${type} (${name}).`);
    }
    const kernel = variable === "kernel" ? (KERNELS.has(type) && "kernel") || (DEPTHWISE.has(type) && "depthwise") || false : false;
    return { "key": `${layer}.${NAMES[variable]}`, kernel };
}

/**
 * The values of `tensor` (PyTorch's, its values a Float64Array) in the layout of our weight of
 * `shape`, as importWeights() converts them: a kernel's axes in our order (`kernel` "kernel" or
 * "depthwise", pytorchKeyOf()'s); anything else as it is.
 */
export function inOurLayout({ values, shape }, ourShape, kernel) {
    let result = values;
    if (kernel === "depthwise") {
        const rank = ourShape.length;
        const split = [ourShape[rank - 2], ourShape[rank - 1], ...shape.slice(2)];
        result = permute(values, split, [...Array.from({ "length": rank - 2 }, (_, axis) => axis + 2), 0, 1]);
    } else if (kernel === "kernel") {
        result = permute(values, shape, kernelOrder(shape.length));
    }
    if (result.length !== ourShape.reduce((product, length) => product * length, 1)) {
        throw new Error(`PyTorch's tensor of shape [${shape}] does not fit our weight of shape [${ourShape}].`);
    }
    return result;
}
