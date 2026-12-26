// The conformance cases of the products, convolutions, pooling, resampling and attention: the
// shapes their kernels treat differently (batches, broadcast batches, an empty sum, strides,
// padding, dilations, groups), and einsum's equations (batches, rows and columns moved, "...",
// the batch dimension as columns, one operand), with numbers from a seed and with edge values.
// Free of Node.

import { BATCH } from "../../../src/core/graph/batch.js";

const x = (shape, extra = {}) => ({ shape, "dtype": "x", ...extra });
const edges = (shape) => x(shape, { "values": "edges" });
// An input of the second swept dtype: the cases with it (`pairs`) meet every pair of dtypes,
// which these ops promote.
const y = (shape) => ({ shape, "dtype": "y" });

// An image [batch, height, width, channels] and a kernel [height, width, in, out].
const IMAGE = [2, 5, 6, 3];
// One whose positions (32) and channels (16) the GPUs' tiles of 16 and 32 divide.
const WHOLE = [2, 4, 4, 16];

// attention's output, made from its inputs as the layer makes it, for its gradient.
const attended = (causal) => (ops, [query, key, value, mask, gradient]) => [query, key, value, mask, ops.attention(query, key, value, mask, causal), gradient];
// maxPool's output, for its gradient.
const pooled = (window, strides = null, padding = "valid", pads = null, ceilMode = false) => (ops, [input, gradient]) => [input, ops.maxPool(input, window, strides, padding, pads, ceilMode), gradient];
// The same of attentionDropout, whose dropout is DROPOUT.
const DROPOUT = { "rate": 0.4, "seed": 3, "stream": "conformance" };
const dropped = (causal) => (ops, [query, key, value, mask, step, gradient]) => [
    query, key, value, mask, step, ops.attentionDropout(query, key, value, mask, step, causal, DROPOUT.rate, DROPOUT.seed, DROPOUT.stream), gradient
];
// The dtypes of the cases of heads of 32, for the kernels by tiles: in 16 bits the gradient's
// difference of two sums of 32 terms (g . v - g . o, 0 at a causal first step) is the size of a
// step of the dtype in the interpreter's decomposition, beyond the sweep's tolerance (bfloat16's
// gave 0.17 where the matrix units gave 0).
const HEADS_OF_32 = ["float32", "float64"];
// The step of a training pass, as the model feeds it.
const step = (value) => ({ "shape": [], "dtype": "uint32", "values": [value] });
// A mask of each position of 2 samples, which hides from the second all of them.
const seesNothing = (positions) => ({ "shape": [2, 1, 1, positions], "dtype": "bool", "values": Array.from({ "length": 2 * positions }, (_, index) => (index < positions && index % 3 !== 1 ? 1 : 0)) });

export const PRODUCT_CASES = [
    ["matmul", [
        { "name": "plain", "inputs": [x([3, 4]), x([4, 2])] },
        { "name": "two dtypes", "pairs": true, "inputs": [x([3, 4]), y([4, 2])] },
        { "name": "edges", "inputs": [edges([5, 27]), edges([27, 3])] },
        { "name": "batched", "inputs": [x([2, 3, 4]), x([2, 4, 5])] },
        { "name": "batches by a matrix", "inputs": [x([2, 3, 4]), x([4, 5])] },
        { "name": "batch", "inputs": [x([BATCH, 4], { "feed": [3, 4] }), x([4, 3])] },
        { "name": "empty sum", "inputs": [x([3, 0]), x([0, 2])] },
        { "name": "long sum", "inputs": [x([2, 600]), x([600, 3])] },
        // Sizes that the GPUs' tiles divide, whose loads and stores check no bounds (tiled.js).
        { "name": "whole tiles", "inputs": [x([32, 48]), x([48, 32])] }
    ]],
    ["matmulTransposed", [
        { "name": "both", "inputs": [x([4, 3]), x([2, 4])], "attrs": { "axesA": [1, 0], "axesB": [1, 0] } },
        { "name": "heads", "inputs": [x([2, 3, 2, 4]), x([2, 5, 2, 4])], "attrs": { "axesA": [0, 2, 1, 3], "axesB": [0, 2, 3, 1] } }
    ]],
    ["einsum", [
        { "name": "attention's scores", "inputs": [x([2, 3, 4, 5]), x([2, 3, 6, 5])], "attrs": { "equation": "bhqd,bhkd->bhqk" } },
        { "name": "rows and columns moved, two dtypes", "pairs": true, "inputs": [x([2, 3, 4]), y([4, 5])], "attrs": { "equation": "bij,jk->kbi" } },
        { "name": "\"...\", the batch dimension as columns", "inputs": [x([4, 3]), x([BATCH, 2, 3], { "feed": [3, 2, 3] })], "attrs": { "equation": "kd,...d->k..." } },
        { "name": "one operand, without \"->\"", "inputs": [x([2, 3, 4])], "attrs": { "equation": "bji" } },
        { "name": "one operand summed", "inputs": [x([2, 3, 4])], "attrs": { "equation": "bij->jb" } },
        { "name": "edges", "inputs": [edges([5, 27]), edges([27, 3])], "attrs": { "equation": "ij,jk" } }
    ]],
    ["dense", [
        { "name": "linear", "inputs": [x([3, 4]), x([4, 5]), x([5])], "attrs": {} },
        { "name": "two dtypes", "pairs": true, "inputs": [x([3, 4]), y([4, 5]), y([5])], "attrs": {} },
        { "name": "relu, edges", "inputs": [edges([3, 27]), edges([27, 4]), edges([4])], "attrs": { "activation": "relu" } }
    ]],
    ["conv2d", [
        { "name": "valid", "inputs": [x(IMAGE), x([3, 3, 3, 4])] },
        { "name": "two dtypes", "pairs": true, "inputs": [x(IMAGE), y([3, 3, 3, 4])] },
        { "name": "same, strides", "inputs": [x(IMAGE), x([3, 2, 3, 4])], "attrs": { "strides": [2, 1], "padding": "same" } },
        { "name": "dilated", "inputs": [x(IMAGE), x([2, 2, 3, 2])], "attrs": { "dilations": [2, 3] } },
        { "name": "groups", "inputs": [x(IMAGE), x([3, 3, 1, 6])], "attrs": { "groups": 3, "padding": "same" } },
        { "name": "pads", "inputs": [x(IMAGE), x([2, 2, 3, 2])], "attrs": { "pads": [1, 0, 2, 1] } },
        { "name": "edges", "inputs": [edges([1, 3, 9, 3]), edges([2, 2, 3, 3])] },
        // A 1 x 1 kernel of stride 1, whose image the GPUs read as a matrix, and a padded one whose
        // sizes their tiles divide (conv-tiled.js).
        { "name": "1 x 1", "inputs": [x(WHOLE), x([1, 1, 16, 16])] },
        { "name": "same, whole tiles", "inputs": [x(WHOLE), x([3, 3, 16, 16])], "attrs": { "padding": "same" } }
    ]],
    ["conv2dBias", [
        { "name": "relu, same", "inputs": [x(IMAGE), x([3, 3, 3, 4]), x([4])], "attrs": { "activation": "relu", "padding": "same" } }
    ]],
    ["conv2dTranspose", [
        { "name": "valid", "inputs": [x([2, 3, 4, 4]), x([3, 3, 3, 4])], "attrs": { "size": [5, 6] } },
        { "name": "strides", "inputs": [x([2, 3, 3, 4]), x([3, 2, 3, 4])], "attrs": { "size": [5, 6], "strides": [2, 2], "padding": "same" } },
        // Channels enough for the GPUs' products, which take a strided one a phase at a time
        // (conv-phases.js); a 1 x 1 kernel's phases between the strides are zeros.
        { "name": "strides, by phases", "inputs": [x([2, 3, 4, 8]), x([3, 3, 8, 8])], "attrs": { "size": [6, 7], "strides": [2, 2], "padding": "same" } },
        { "name": "strides, 1 x 1", "inputs": [x([2, 3, 3, 8]), x([1, 1, 8, 8])], "attrs": { "size": [6, 6], "strides": [2, 2], "padding": "same" } },
        { "name": "groups", "inputs": [x([2, 3, 4, 6]), x([3, 3, 1, 6])], "attrs": { "size": [5, 6], "groups": 3 } },
        { "name": "1 x 1", "inputs": [x(WHOLE), x([1, 1, 16, 16])], "attrs": { "size": [4, 4] } },
        { "name": "same, whole tiles", "inputs": [x(WHOLE), x([3, 3, 16, 16])], "attrs": { "size": [4, 4], "padding": "same" } }
    ]],
    ["conv2dKernelGradient", [
        { "name": "valid", "inputs": [x(IMAGE), x([2, 3, 4, 4])], "attrs": { "size": [3, 3] } },
        { "name": "strides, same", "inputs": [x(IMAGE), x([2, 3, 6, 4])], "attrs": { "size": [3, 2], "strides": [2, 1], "padding": "same" } },
        { "name": "1 x 1", "inputs": [x(WHOLE), x(WHOLE)], "attrs": { "size": [1, 1] } },
        { "name": "same, whole tiles", "inputs": [x(WHOLE), x(WHOLE)], "attrs": { "size": [2, 2], "padding": "same" } }
    ]],
    ["conv3d", [
        { "name": "valid", "inputs": [x([1, 4, 4, 5, 2]), x([2, 2, 3, 2, 3])] },
        { "name": "same, strides", "inputs": [x([1, 4, 4, 5, 2]), x([2, 2, 2, 2, 3])], "attrs": { "strides": [2, 1, 2], "padding": "same" } }
    ]],
    ["conv3dTranspose", [
        { "name": "valid", "inputs": [x([1, 3, 3, 3, 3]), x([2, 2, 3, 2, 3])], "attrs": { "size": [4, 4, 5] } }
    ]],
    ["conv3dKernelGradient", [
        { "name": "valid", "inputs": [x([1, 4, 4, 5, 2]), x([1, 3, 3, 3, 3])], "attrs": { "size": [2, 2, 3] } }
    ]],
    ["maxPool", [
        { "name": "2-D", "inputs": [x(IMAGE)], "attrs": { "window": [2, 2] } },
        { "name": "same, edges", "inputs": [edges([1, 3, 9, 3])], "attrs": { "window": [2, 3], "strides": [1, 2], "padding": "same" } },
        { "name": "1-D", "inputs": [x([2, 7, 3])], "attrs": { "window": [3], "strides": [2] } },
        // PyTorch's padding: pads, and a last window of ceilMode past them.
        { "name": "pads, ceil, edges", "inputs": [edges([1, 6, 7, 3])], "attrs": { "window": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1], "ceilMode": true } },
        { "name": "1-D, pads after", "inputs": [x([2, 8, 3])], "attrs": { "window": [3], "strides": [2], "pads": [0, 1], "ceilMode": true } }
    ]],
    ["maxPoolGrad", [
        { "name": "2-D, ties", "inputs": [x(IMAGE, { "values": [1, 2, 2, 0, -1, 2] }), x([2, 2, 3, 3])], "prepare": pooled([2, 2]), "attrs": { "window": [2, 2] } },
        { "name": "same, overlapping, edges", "inputs": [edges(IMAGE), x([2, 3, 3, 3])], "prepare": pooled([3, 3], [2, 2], "same"), "attrs": { "window": [3, 3], "strides": [2, 2], "padding": "same" } },
        // Windows apart (a stride as long as the window), which the GPUs take in one pass.
        { "name": "same, apart, edges", "inputs": [edges([1, 5, 7, 3]), x([1, 3, 3, 3])], "prepare": pooled([2, 3], [2, 3], "same"), "attrs": { "window": [2, 3], "strides": [2, 3], "padding": "same" } },
        { "name": "1-D", "inputs": [x([2, 7, 3]), x([2, 3, 3])], "prepare": pooled([3], [2]), "attrs": { "window": [3], "strides": [2] } },
        { "name": "pads, ceil, overlapping, edges", "inputs": [edges([1, 6, 7, 3]), x([1, 4, 4, 3])], "prepare": pooled([3, 3], [2, 2], "valid", [1, 1, 1, 1], true), "attrs": { "window": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1], "ceilMode": true } },
        { "name": "pads, ceil, apart", "inputs": [x([1, 5, 7, 3]), x([1, 3, 4, 3])], "prepare": pooled([2, 2], [2, 2], "valid", [1, 0, 0, 0], true), "attrs": { "window": [2, 2], "strides": [2, 2], "pads": [1, 0, 0, 0], "ceilMode": true } }
    ]],
    ["avgPool", [
        { "name": "2-D", "inputs": [x(IMAGE)], "attrs": { "window": [2, 2] } },
        { "name": "same", "inputs": [x(IMAGE)], "attrs": { "window": [3, 2], "strides": [2, 1], "padding": "same" } },
        { "name": "3-D", "inputs": [x([1, 4, 4, 4, 2])], "attrs": { "window": [2, 2, 2] } },
        // PyTorch's padding: the padding not counted, counted, and a last window of ceilMode
        // counted only up to the padding.
        { "name": "pads", "inputs": [x(IMAGE)], "attrs": { "window": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1] } },
        { "name": "pads, counted", "inputs": [x(IMAGE)], "attrs": { "window": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1], "countPadding": true } },
        { "name": "pads, ceil, counted", "inputs": [x([2, 6, 7, 3])], "attrs": { "window": [3, 3], "strides": [2, 2], "pads": [1, 0, 1, 1], "ceilMode": true, "countPadding": true } }
    ]],
    ["resample", ["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"].flatMap((method) => [
        { "name": `${method}, up`, "inputs": [x(IMAGE)], "attrs": { "axis": 1, "size": 8, method } },
        { "name": `${method}, down`, "inputs": [x(IMAGE)], "attrs": { "axis": 2, "size": 4, method } },
        { "name": `${method}, transposed`, "inputs": [x(IMAGE)], "attrs": { "axis": 2, "size": 3, method, "transposed": true } }
    ])],
    ["resize", [
        { "name": "linear", "inputs": [x(IMAGE)], "attrs": { "size": [7, 4] } },
        { "name": "area, not antialiased", "inputs": [x(IMAGE)], "attrs": { "size": [3, 9], "method": "area", "antialias": false } }
    ]],
    ["attention", [
        { "name": "unmasked", "inputs": [x([2, 3, 2, 4]), x([2, 5, 2, 4]), x([2, 5, 2, 3]), { "shape": [], "dtype": "bool", "values": [1] }] },
        { "name": "padding mask", "inputs": [x([2, 3, 2, 4]), x([2, 5, 2, 4]), x([2, 5, 2, 3]), { "shape": [2, 1, 1, 5], "dtype": "bool", "values": [1, 1, 0, 1, 0] }] },
        { "name": "causal", "inputs": [x([2, 4, 2, 4]), x([2, 4, 2, 4]), x([2, 4, 2, 3]), { "shape": [], "dtype": "bool", "values": [1] }], "attrs": { "causal": true } },
        // Heads of 32, which the GPUs' float32 kernels by tiles take where the device's subgroups
        // shuffle (HEADS_OF_32).
        { "name": "heads of 32", "inputs": [x([2, 5, 2, 32]), x([2, 7, 2, 32]), x([2, 7, 2, 32]), { "shape": [2, 1, 1, 7], "dtype": "bool", "values": [1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1] }], "dtypes": HEADS_OF_32 }
    ]],
    ["attentionGrad", [
        ...[false, true].map((causal) => ({
            "name": causal ? "causal" : "masked",
            "inputs": [x([2, 4, 2, 4]), x([2, 4, 2, 4]), x([2, 4, 2, 3]), { "shape": [2, 1, 1, 4], "dtype": "bool", "values": [1, 0, 1, 1] }, x([2, 4, 2, 3])],
            "prepare": attended(causal),
            "attrs": { causal }
        })),
        {
            "name": "heads of 32, causal",
            "inputs": [x([2, 6, 2, 32]), x([2, 6, 2, 32]), x([2, 6, 2, 32]), { "shape": [], "dtype": "bool", "values": [1] }, x([2, 6, 2, 32])],
            "prepare": attended(true),
            "attrs": { "causal": true },
            "dtypes": HEADS_OF_32
        }
    ]],
    ["attentionDropout", [
        { "name": "padding mask", "inputs": [x([2, 3, 2, 4]), x([2, 5, 2, 4]), x([2, 5, 2, 3]), { "shape": [2, 1, 1, 5], "dtype": "bool", "values": [1, 1, 0, 1, 0] }, step(7)], "attrs": DROPOUT },
        { "name": "causal, the last step", "inputs": [x([2, 6, 2, 4]), x([2, 6, 2, 4]), x([2, 6, 2, 3]), { "shape": [], "dtype": "bool", "values": [1] }, step(2 ** 32 - 1)], "attrs": { ...DROPOUT, "causal": true } },
        { "name": "edges", "inputs": [edges([1, 5, 1, 3]), edges([1, 5, 1, 3]), edges([1, 5, 1, 2]), { "shape": [], "dtype": "bool", "values": [1] }, step(1)], "attrs": DROPOUT },
        { "name": "a sample that sees nothing", "inputs": [x([2, 3, 2, 4]), x([2, 5, 2, 4]), x([2, 5, 2, 3]), seesNothing(5), step(9)], "attrs": DROPOUT },
        // More positions than a GPU kernel keeps the bits of in one vec4u (128).
        { "name": "long rows", "inputs": [x([1, 3, 1, 4]), x([1, 150, 1, 4]), x([1, 150, 1, 3]), { "shape": [], "dtype": "bool", "values": [1] }, step(4)], "attrs": DROPOUT }
    ]],
    ["attentionDropoutGrad", [
        ...[false, true].map((causal) => ({
            "name": causal ? "causal" : "masked",
            "inputs": [x([2, 4, 2, 4]), x([2, 4, 2, 4]), x([2, 4, 2, 3]), { "shape": [2, 1, 1, 4], "dtype": "bool", "values": [1, 0, 1, 1] }, step(5), x([2, 4, 2, 3])],
            "prepare": dropped(causal),
            "attrs": { ...DROPOUT, causal }
        })),
        {
            "name": "long rows, a sample that sees nothing",
            "inputs": [x([2, 3, 1, 4]), x([2, 150, 1, 4]), x([2, 150, 1, 3]), seesNothing(150), step(6), x([2, 3, 1, 3])],
            "prepare": dropped(false),
            "attrs": DROPOUT
        },
        {
            "name": "long rows, causal",
            "inputs": [x([1, 130, 1, 2]), x([1, 130, 1, 2]), x([1, 130, 1, 2]), { "shape": [], "dtype": "bool", "values": [1] }, step(8), x([1, 130, 1, 2])],
            "prepare": dropped(true),
            "attrs": { ...DROPOUT, "causal": true }
        }
    ]]
];
