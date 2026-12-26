// The models the ONNX export is tested on, and the import with it: a Dense layer with every
// built-in activation, the convolutions, pools, normalizations, dropout, resizing, padding, the
// recurrent layers, attention, an embedding, picks and sums with an index each, sorts and top k's,
// einsum's products, a small CNN.
// name -> [input shape, the layers on the input, the input's dtype (float32 where not given)].
// Free of Node.

import gw from "../../src/index.js";

const L = gw.layers;
// An index for every position, the tokens' own (from 6 on, naming none of the 6): values picked
// along the last axis, and added up into 4 positions there.
class Along extends L.Layer {
    call([tokens], ops) {
        const values = ops.sin(ops.cast(tokens, "float32"));
        return ops.concat([ops.takeAlong(values, tokens, 1), ops.addAlong(values, tokens, 1, 4)], 1);
    }
}

// Sorts along each axis behind the batch, both ways, the top 2 and the smallest 3, their values
// and positions (as floats), side by side.
class Sorted extends L.Layer {
    call([x], ops) {
        const sorts = [ops.sort(x, -1), ops.sort(x, 1, true), ops.argSort(x, 1), ops.topK(x, 2), ops.argTopK(x, 2), ops.topK(x, 3, 1, false), ops.argTopK(x, 3, 1, false)];
        return ops.concat(sorts.map((value) => ops.reshape(ops.cast(value, "float32"), [value.shape[0], -1])), 1);
    }
}

// einsum: the steps' scores against each other, "..." against a matrix, the batch dimension as
// columns (and moved back to the front), one operand summed, side by side.
class Products extends L.Layer {
    call([x], ops) {
        const weights = ops.constant(Array.from({ "length": 12 }, (_, index) => Math.sin(index + 1)), [3, 4], "float32");
        const products = [
            ops.einsum("bqd,bkd->bqk", x, x), ops.einsum("...d,kd->...k", x, weights),
            ops.einsum("kb->bk", ops.einsum("kd,bd->kb", weights, ops.reduceSum(x, [1]))), ops.einsum("bqd->bd", x)
        ];
        return ops.concat(products.map((value) => ops.reshape(value, [value.shape[0], -1])), 1);
    }
}

export const ACTIVATIONS = ["linear", "relu", "sigmoid", "softmax", "tanh", "gelu", "silu", "leakyRelu", "geluExact", "elu", "selu", "softplus", "softsign", "hardSigmoid", "hardSilu", "mish", "exp"];

export const ONNX_CASES = {
    ...Object.fromEntries(ACTIVATIONS.map((activation) => [`dense-${activation}`, [[6], (x) => new L.Dense({ "units": 4, activation }).connect(x)]])),
    "conv-strided": [[9, 9, 3], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "strides": 2 }).connect(x)],
    "conv-dilated-same": [[9, 9, 3], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "dilationRate": 2, "padding": "same", "activation": "relu" }).connect(x)],
    "conv-groups": [[8, 8, 4], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "groups": 2, "padding": "same" }).connect(x)],
    "depthwise": [[8, 8, 3], (x) => new L.DepthwiseConv2D({ "kernelSize": 3, "padding": "same" }).connect(x)],
    "separable": [[8, 8, 3], (x) => new L.SeparableConv2D({ "filters": 5, "kernelSize": 3 }).connect(x)],
    "conv1d": [[10, 3], (x) => new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "same" }).connect(x)],
    "conv3d": [[4, 6, 6, 2], (x) => new L.Conv3D({ "filters": 3, "kernelSize": 3 }).connect(x)],
    "pools": [[8, 8, 3], (x) => new L.AveragePooling2D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(new L.MaxPooling2D({ "poolSize": 2, "padding": "same" }).connect(x))],
    "pool1d": [[9, 3], (x) => new L.MaxPooling1D({ "poolSize": 2 }).connect(x)],
    // PyTorch's padding: by number, ceil_mode, count_include_pad, padding_mode, output_padding.
    "conv-pads": [[7, 6, 3], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": [[1, 2], [0, 1]] }).connect(x)],
    "conv-reflect": [[6, 6, 2], (x) => new L.Conv2D({ "filters": 3, "kernelSize": 3, "padding": 1, "paddingMode": "reflect" }).connect(x)],
    "pools-ceil": [[7, 6, 3], (x) => new L.AveragePooling2D({ "poolSize": 3, "strides": 2, "padding": 1, "ceilMode": true, "countPadding": true }).connect(new L.MaxPooling2D({ "poolSize": 3, "strides": 2, "padding": [[1, 0], [0, 1]], "ceilMode": true }).connect(x))],
    "pool1d-pads": [[9, 3], (x) => new L.AveragePooling1D({ "poolSize": 3, "strides": 2, "padding": 1 }).connect(x)],
    "transpose-pads": [[5, 5, 2], (x) => new L.Conv2DTranspose({ "filters": 3, "kernelSize": 3, "strides": 2, "padding": 1, "outputPadding": 1 }).connect(x)],
    "global": [[6, 6, 3], (x) => new L.GlobalAveragePooling2D().connect(x)],
    "batchnorm": [[6, 6, 3], (x) => new L.BatchNormalization().connect(x)],
    "layernorm": [[5, 4], (x) => new L.LayerNormalization().connect(x)],
    "dropout": [[6], (x) => new L.Dense({ "units": 3 }).connect(new L.Dropout({ "rate": 0.5 }).connect(x))],
    "transpose-conv": [[5, 5, 2], (x) => new L.Conv2DTranspose({ "filters": 3, "kernelSize": 3, "strides": 2, "padding": "same" }).connect(x)],
    "transpose-valid": [[4, 4, 2], (x) => new L.Conv2DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2 }).connect(x)],
    "resize-linear": [[4, 6, 2], (x) => new L.Resize({ "size": [7, 9] }).connect(x)],
    "resize-lanczos": [[6, 6, 2], (x) => new L.Resize({ "size": [3, 4], "method": "lanczos3" }).connect(x)],
    "resize-area": [[6, 6, 1], (x) => new L.Resize({ "size": [4, 4], "method": "area" }).connect(x)],
    "resize-nearest": [[3, 3, 2], (x) => new L.Resize({ "scale": 2, "method": "nearest" }).connect(x)],
    "padding": [[4, 4, 2], (x) => new L.ZeroPadding2D({ "padding": [[1, 0], [0, 2]] }).connect(x)],
    "lstm": [[5, 3], (x) => new L.LSTM({ "units": 4 }).connect(x)],
    "gru": [[5, 3], (x) => new L.GRU({ "units": 4, "returnSequences": true }).connect(x)],
    "rnn-bidirectional": [[5, 3], (x) => new L.Bidirectional({ "layer": new L.SimpleRNN({ "units": 2 }) }).connect(x)],
    "attention": [[6, 8], (x) => new L.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true }).connect(x)],
    "along": [[6], (x) => new Along().connect(x), "int32"],
    "sorted": [[4, 5], (x) => new Sorted().connect(x)],
    "einsum": [[5, 4], (x) => new Products().connect(x)],
    "embedding": [[5], (x) => new L.Dense({ "units": 3 }).connect(new L.Embedding({ "inputDim": 7, "outputDim": 4 }).connect(x)), "int32"],
    "cnn": [[8, 8, 2], (x) => new L.Dense({ "units": 3, "activation": "softmax" }).connect(new L.Flatten().connect(new L.MaxPooling2D().connect(new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(x))))]
};
