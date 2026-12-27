// GPU cases: the kernels that are not element-wise. Products (tiled, split, of transposes),
// reductions, attention, a recurrent layer's sequence, convolutions, gathering and joining, random
// numbers, composite ops, rewrite rules and quantization.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { attentionGradTilesTake } from "../../../src/backend/webgpu/shaders/attention-grad-tiles.js";
import { attentionTilesTake } from "../../../src/backend/webgpu/shaders/attention-tiles.js";
import { blockingOf } from "../../../src/backend/webgpu/shaders/blocks.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { SEQUENCE_ACTIVATIONS } from "../../../src/ops/definitions/composite/recurrent-cells.js";
import { attentionGraph, caseList, check, same, throws, stepOf, newGraph, compare, kernelsOf, gpuBackend, gpuKernel } from "./checks.js";

export const { cases, add } = caseList();

add("matmul: shapes that are not multiples of the tile, the batch dimension, and integers", async ({ device }) => {
    const random = new Random(3, "matmul");
    for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [17, 33, 5], [64, 128, 64], [2, 300, 40], [40, 7, 1]]) {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [rows, inner]);
        const b = ops.input("b", [inner, columns]);
        await compare(device, graph, { "fetches": [ops.matmul(a, b)] }, {
            "a": [Array.from({ "length": rows * inner }, () => random.normal()), [rows, inner]],
            "b": [Array.from({ "length": inner * columns }, () => random.normal()), [inner, columns]]
        }, { "tolerance": 1e-4 });
    }

    // Products and sums of 32-bit integers wrap, in any order, so the result is exact.
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 20], "int32");
    const b = ops.input("b", [20, 3], "int32");
    const weights = ops.input("weights", [BATCH, 2]);
    const product = ops.matmul(a, b);
    // The gradient form: the batch is the inner dimension.
    const gradient = ops.matmul(ops.transpose(weights), ops.cast(product, "float32"));
    await compare(device, graph, { "fetches": [product, gradient] }, {
        "a": [Array.from({ "length": 5 * 20 }, () => random.below(2 ** 30) - 2 ** 29), [5, 20], "int32"],
        "b": [Array.from({ "length": 20 * 3 }, () => random.below(2 ** 20)), [20, 3], "int32"],
        "weights": [Array.from({ "length": 5 * 2 }, () => random.normal() * 1e-9), [5, 2]]
    }, { "tolerance": 1e-4 });
});

add("matmul: a matrix applied to the last axis, batches of products, and a Dense layer on a sequence", async ({ device }) => {
    const random = new Random(31, "batched matmul");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    // More products than a grid dimension allows (65535) makes the grid loop over them.
    for (const [aShape, bShape] of [[[2, 17, 33], [33, 5]], [[3, 2, 17, 9], [3, 2, 9, 20]], [[70000, 1, 2], [70000, 2, 1]]]) {
        const { graph, ops } = newGraph();
        await compare(device, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
            "a": [numbers(count(aShape)), aShape],
            "b": [numbers(count(bShape)), bShape]
        }, { "tolerance": 1e-4 });
    }
    // With the batch dimension, and int32 products, which wrap exactly in every product.
    {
        const { graph, ops } = newGraph();
        const steps = ops.input("steps", [BATCH, 5, 7]);
        const queries = ops.input("queries", [BATCH, 4, 5, 7]);
        const keys = ops.input("keys", [BATCH, 4, 7, 6]);
        const ints = ops.input("ints", [BATCH, 3, 20], "int32");
        const fetches = [
            ops.matmul(steps, ops.input("matrix", [7, 3])),
            ops.matmul(queries, keys),
            ops.matmul(ints, ops.input("own", [BATCH, 20, 2], "int32"))
        ];
        await compare(device, graph, { fetches }, {
            "steps": [numbers(70), [2, 5, 7]],
            "matrix": [numbers(21), [7, 3]],
            "queries": [numbers(280), [2, 4, 5, 7]],
            "keys": [numbers(336), [2, 4, 7, 6]],
            "ints": [Array.from({ "length": 120 }, () => random.below(2 ** 30) - 2 ** 29), [2, 3, 20], "int32"],
            "own": [Array.from({ "length": 80 }, () => random.below(2 ** 20)), [2, 20, 2], "int32"]
        }, { "tolerance": 1e-4 });
    }
    // A Dense layer on a sequence: one kernel that adds the bias and applies relu.
    const { graph, ops } = newGraph();
    const x = ops.mul(ops.input("x", [BATCH, 3, 20]), 1.5);
    const fetches = [ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [20, 5])), ops.input("bias", [5])))];
    await compare(device, graph, { fetches }, { "x": [numbers(120), [2, 3, 20]], "kernel": [numbers(100), [20, 5]], "bias": [numbers(5), [5]] }, { "tolerance": 1e-5 });
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check(kernels.includes(gpuKernel("dense.tiled")), `a Dense layer on a sequence is one kernel: ${kernels.join(", ")}`);
});

add("products with long sums split into chunks: matmul, dense and quantizedMatmul, as the interpreter", async ({ device }) => {
    const random = new Random(35, "split");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const integers = (count, bits) => Array.from({ "length": count }, () => random.below(2 ** bits) - 2 ** (bits - 1));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    const split = { "matmul": gpuKernel("matmul.split"), "dense": gpuKernel("dense.split"), "quantizedMatmul": gpuKernel("quantizedMatmul.split") };
    // Chunks of 80 terms and a shorter last one, with partial tiles on both sides; a batch of
    // products; one chunk, which stores its results itself; an empty sum.
    for (const [aShape, bShape] of [[[17, 300], [300, 5]], [[70, 1000], [1000, 40]], [[3, 33, 200], [3, 200, 40]], [[3, 5], [5, 2]], [[4, 0], [0, 3]]]) {
        const { graph, ops } = newGraph();
        await compare(device, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
            "a": [numbers(count(aShape)), aShape],
            "b": [numbers(count(bShape)), bShape]
        }, { "tolerance": 1e-4, "kernels": split });
    }
    // int32 products, which wrap exactly in any order, and float16, summed in float32 and rounded once.
    {
        const { graph, ops } = newGraph();
        const x = ops.mul(ops.input("x", [BATCH, 300]), 1.5);
        const fetches = [
            ops.matmul(ops.input("ints", [BATCH, 300], "int32"), ops.input("intKernel", [300, 3], "int32")),
            ops.matmul(ops.cast(x, "float16"), ops.cast(ops.input("half", [300, 6]), "float16"))
        ];
        await compare(device, graph, { fetches }, {
            "x": [numbers(5 * 300), [5, 300]],
            "ints": [integers(5 * 300, 32), [5, 300], "int32"],
            "intKernel": [integers(300 * 3, 32), [300, 3], "int32"],
            "half": [numbers(300 * 6), [300, 6]]
        }, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), "kernels": split });
    }
    // A Dense layer (matmul is not forced, which would keep it out of the rewrite to dense), and
    // products of codes.
    {
        const { graph, ops } = newGraph();
        const x = ops.mul(ops.input("x", [BATCH, 300]), 1.5);
        const fetches = [
            ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [300, 40])), ops.input("bias", [40]))),
            ops.quantizedMatmul(ops.input("codes", [BATCH, 300], "int8"), ops.input("rows", [BATCH, 1]), ops.input("kernelCodes", [300, 19], "int4"), ops.input("columns", [19]))
        ];
        const kernels = { "dense": split.dense, "quantizedMatmul": split.quantizedMatmul };
        await compare(device, graph, { fetches }, {
            "x": [numbers(5 * 300), [5, 300]],
            "kernel": [numbers(300 * 40), [300, 40]],
            "bias": [numbers(40), [40]],
            "codes": [integers(5 * 300, 8), [5, 300], "int8"],
            "rows": [numbers(5), [5, 1]],
            "kernelCodes": [integers(300 * 19, 4), [300, 19], "int4"],
            "columns": [numbers(19), [19]]
        }, { "tolerance": 1e-4, kernels });
        const chosen = kernelsOf(device, graph, { fetches }, 5, kernels).nodes.map((node) => node.kernel);
        check(Object.values(kernels).every((name) => chosen.includes(name)), `the split kernels: ${chosen.join(", ")}`);
    }

    // Kernel selection splits a long sum of few tiles, and keeps a short one in one pass; a sum
    // longer than 8,192 terms it splits however many tiles it has.
    for (const [rows, inner, expected] of [[64, 1024, gpuKernel("matmul.split")], [64, 128, gpuKernel("matmul.tiled")], [1024, 1024, gpuKernel("matmul.tiled")], [1024, 9000, gpuKernel("matmul.split")]]) {
        const { graph: product, ops: build } = newGraph();
        const result = build.matmul(build.input("a", [rows, inner]), build.input("b", [inner, rows]));
        const kernels = kernelsOf(device, product, { "fetches": [result] }).nodes.map((node) => node.kernel);
        check(kernels.includes(expected), `a sum of ${inner}: ${kernels.join(", ")}`);
    }

    // The kernel gradient's partial sums take 32 MB at most (2^23 values, PARTIAL_SUMS of
    // conv-tiled.js), however long its sums: the U-Net's of 128 channels to 64 on images of 64 x 64
    // at batch 16, whose blocks of 8 x 4 on "vulkan" and "cuda" take 111 chunks where 1,024
    // workgroups would ask for 114 (33.6 MB); of 128 to 128 at 16 x 16 at batch 128 (once 36 MB).
    for (const [batch, size, inChannels, outChannels] of [[16, 64, 128, 64], [128, 16, 128, 128]]) {
        const { graph: wide, ops: build } = newGraph();
        const fetches = [build.conv2dKernelGradient(build.mul(build.input("x", [BATCH, size, size, inChannels]), 1), build.mul(build.input("g", [BATCH, size, size, outChannels]), 1), [3, 3], [1, 1], "same")];
        const { peakMemory } = kernelsOf(device, wide, { fetches }, batch);
        const values = 4 * (batch * size * size * (inChannels + outChannels) + 3 * 3 * inChannels * outChannels);
        check(peakMemory - values <= 2 ** 25, `${(peakMemory - values) / 2 ** 20} MB of partial sums, ${inChannels} channels to ${outChannels}`);
    }
});

add("a matmul of transposes reads them as they are on the GPU, with either kernel, as the interpreter", async ({ device }) => {
    const random = new Random(36, "transposed");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // Computed on the GPU, as in a model.
    const x = ops.mul(ops.input("x", [BATCH, 300]), 1);
    const g = ops.mul(ops.input("g", [BATCH, 33]), 1);
    const w = ops.mul(ops.input("w", [40, 300]), 1);
    const sequence = ops.mul(ops.input("sequence", [BATCH, 5, 300]), 1);
    const q = ops.mul(ops.input("q", [BATCH, 9, 2, 16]), 1);
    const k = ops.mul(ops.input("k", [BATCH, 11, 2, 16]), 1);
    const ints = ops.add(ops.input("ints", [BATCH, 300], "int32"), 0);
    const fetches = [
        ops.matmul(ops.transpose(x), g),                                            // a weight's gradient
        ops.matmul(x, ops.transpose(w)),                                            // an input's gradient
        ops.matmul(sequence, ops.transpose(w)),                                     // the same on a sequence
        ops.matmul(ops.transpose(q, [0, 2, 1, 3]), ops.transpose(k, [0, 2, 3, 1])),  // attention's scores
        ops.matmul(ops.transpose(ints), ints),                                      // int32 products wrap
        ops.matmul(ops.transpose(ops.cast(x, "float16")), ops.cast(g, "float16"))
    ];
    const feeds = {
        "x": [numbers(900), [3, 300]],
        "g": [numbers(99), [3, 33]],
        "w": [numbers(12000), [40, 300]],
        "sequence": [numbers(4500), [3, 5, 300]],
        "q": [numbers(864), [3, 9, 2, 16]],
        "k": [numbers(1056), [3, 11, 2, 16]],
        "ints": [Array.from({ "length": 900 }, () => random.below(2 ** 32) - 2 ** 31), [3, 300], "int32"]
    };
    // The kernel that kernel selection prefers, and each one forced; the split one in several
    // chunks where the sum has 300 terms.
    for (const kernels of [{}, { "matmulTransposed": gpuKernel("matmulTransposed.tiled") }, { "matmulTransposed": gpuKernel("matmulTransposed.split") }]) {
        await compare(device, graph, { fetches }, feeds, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), kernels });
        const nodes = kernelsOf(device, graph, { fetches }, 3, kernels).nodes;
        check(!nodes.some((node) => node.op === "transpose"), `no transposes: ${nodes.map((node) => node.op).join(", ")}`);
        check(nodes.filter((node) => node.op === "matmulTransposed" && node.kernel.startsWith(gpuKernel(""))).length === fetches.length, `the products: ${nodes.map((node) => node.kernel).join(", ")}`);
    }
});

add("reduceMaxGrad on the GPU: ties share, NaN and signed zeros count, small and large groups", async ({ device }) => {
    const random = new Random(37, "max gradient");
    const { graph, ops } = newGraph();
    const x = ops.mul(ops.input("x", [BATCH, 8, 6]), 1);
    const long = ops.mul(ops.input("long", [BATCH, 1000]), 1);
    const cases = [[ops.reshape(x, [BATCH, 4, 2, 3, 2]), [2, 4], false], [x, [2], true], [x, [1, 2], false], [long, [1], false]];
    const feeds = {};
    const fetches = cases.map(([value, axes, keepDims], index) => {
        const y = ops.reduceMax(value, axes, keepDims);
        const shape = y.shape.map((size) => (size === BATCH ? 2 : size));
        feeds[`g${index}`] = [Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => random.normal()), shape];
        return ops.reduceMaxGrad(value, y, ops.input(`g${index}`, y.shape), axes, keepDims);
    });
    // Values from a few, so that many tie, with NaN and both zeros among them.
    const few = [0, -0, 1, 2, 2, NaN, -1, 3];
    feeds.x = [Array.from({ "length": 96 }, () => few[random.below(few.length)]), [2, 8, 6]];
    feeds.long = [Array.from({ "length": 2000 }, () => (random.below(50) === 0 ? 9 : random.normal())), [2, 1000]];
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-6 });
    const kernels = kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op === "reduceMaxGrad").map((node) => node.kernel);
    same(kernels, new Array(4).fill(gpuKernel("reduceMaxGrad.groups")), "the kernels");
});

const attentionKernels = () => ({ "attention": gpuKernel("attention.rows"), "attentionGrad": gpuKernel("attentionGrad.rows") });

add("attention and its gradient on the GPU: masks, the causal mask, steps that see nothing, long sequences and wide heads", async ({ device }) => {
    const random = new Random(43, "attention");
    // More steps and positions than a workgroup's rows; sizes that are not multiples of 4; a mask
    // per position that hides everything from the second sample; a mask per step and position
    // with the causal mask, which leaves some steps nothing; a mask per head; fewer and more
    // positions than steps under the causal mask.
    const { graph, fetches, feeds } = attentionGraph(random, [
        [[70, 70, 2, 16, 16], null, true],
        [[5, 7, 3, 6, 5], [BATCH, 1, 1, 7], false],
        [[9, 9, 2, 3, 2], [BATCH, 1, 9, 9], true],
        [[4, 6, 3, 4, 4], [BATCH, 3, 4, 6], false],
        [[4, 70, 1, 8, 8], null, true],
        [[70, 5, 1, 8, 8], [BATCH, 1, 1, 5], true]
    ]);
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4 });
    const kernels = new Set(kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel));
    same([...kernels].sort(), Object.values(attentionKernels()).sort(), "the kernels");
    // Heads of 64, whose tiles hold fewer rows than a workgroup has, and a mask per position;
    // the row kernels pay for them only on long sequences (fusesWell(), rowsCost()), so they are forced.
    const wide = attentionGraph(random, [[[80, 75, 1, 64, 60], [BATCH, 1, 1, 75], true]]);
    await compare(device, wide.graph, { "fetches": wide.fetches }, wide.feeds, { "tolerance": 1e-4, "kernels": attentionKernels() });
});

add("attention with heads of 64 over short sequences: kept whole where the device's tiled kernels take it, else its decomposition, as the interpreter's", async ({ device }) => {
    const random = new Random(48, "attention whole");
    // Causal, and a mask per position whose second sample sees nothing; values of 64 and 32.
    const { graph, fetches, feeds } = attentionGraph(random, [
        [[40, 40, 2, 64, 64], null, true],
        [[33, 50, 1, 64, 32], [BATCH, 1, 1, 50], false]
    ]);
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4 });
    const kernels = new Set(kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel));
    // The row kernels lose there (fusesWell()): the ops stay whole only for the tiled ones (where
    // the device's subgroups shuffle and it has the workgroup memory: "webgpu" with "subgroups").
    const tiled = graph.nodes.filter((node) => node.op === "attention" || node.op === "attentionGrad")
        .every((node) => (node.op === "attention" ? attentionTilesTake : attentionGradTilesTake)(node, device));
    same([...kernels].sort(), tiled ? [gpuKernel("attention.tiles"), gpuKernel("attentionGrad.tiles")].sort() : [], "the kernels");
});

// `device` with its target changed by `changes`: the rest is the device's.
const withTarget = (device, changes) => new Proxy(device, {
    get(target, key) {
        if (key === "target") {
            return { ...target.target, ...changes };
        }
        const value = Reflect.get(target, key, target);
        return typeof value === "function" ? value.bind(target) : value;
    }
});

// `device` as one of `bytes` of workgroup memory: its target says so.
const withWorkgroupMemory = (device, bytes) => withTarget(device, { "sharedPerBlock": bytes });

add("attention and its gradient by tiles: heads of 32 and 64 in tiles of 32 and of 16 rows, masks, the causal mask, steps that see nothing, as the interpreter's", async ({ device }) => {
    const random = new Random(49, "attention tiles");
    // Steps and positions not of the tiles' rows, and of them; more of either; masks per pair, per
    // head and per position (whose second sample sees nothing), the causal mask.
    const { graph, fetches, feeds } = attentionGraph(random, [
        [[70, 70, 3, 64, 64], null, true],
        [[40, 50, 2, 32, 32], [BATCH, 1, 40, 50], false],
        [[40, 40, 2, 32, 64], [BATCH, 2, 40, 40], true],
        [[100, 64, 2, 64, 32], [BATCH, 1, 1, 64], true],
        [[64, 100, 3, 64, 64], [BATCH, 1, 64, 100], false],
        [[96, 96, 1, 32, 32], null, false]
    ]);
    const nodes = graph.nodes.filter((node) => node.op === "attention" || node.op === "attentionGrad");
    const takes = (on) => nodes.every((node) => (node.op === "attention" ? attentionTilesTake : attentionGradTilesTake)(node, on));
    // As the device is (tiles of 32 rows where it has 44 KB), and as one of WebGPU's 32 KB, whose
    // tiles of 16 rows hold heads of 64.
    const devices = [device, withWorkgroupMemory(device, 32768)].filter(takes);
    if (devices.length === 0) {
        // SwiftShader's subgroups of 4 hold no row's 8 invocations; a device without subgroups.
        return { "skipped": `${device.name} takes no attention by tiles: subgroups ${device.target.shuffles ? `of ${device.target.subgroupSize}` : "that do not shuffle"}, ${device.target.sharedPerBlock ?? 0} bytes of workgroup memory` };
    }
    const kernels = { "attention": gpuKernel("attention.tiles"), "attentionGrad": gpuKernel("attentionGrad.tiles") };
    for (const on of devices) {
        await compare(on, graph, { fetches }, feeds, { "tolerance": 1e-4, kernels });
    }
    return null;
});

add("lstm and gru on the GPU: a sequence in one dispatch or in parts, masked or by one bool, either way, of the activations the kernel takes, of two columns an invocation too; a layer too wide for it, its decomposition", async ({ device }) => {
    for (const cell of ["lstm", "gru"]) {
        const gates = cell === "lstm" ? 4 : 3;
        // The widest layer of a column an invocation (256 columns); a step of one unit; masks per step,
        // and one bool that masks every step. Linear gates multiply the cell step after step: their
        // inputs are smaller, so that it stays finite. `parts`: on a device that walks so many steps
        // a dispatch, a sequence in parts. Then layers of two columns an invocation, the first's
        // weights in registers and the second's read from memory (99 units: a GRU's columns do not
        // divide evenly, so that the last invocations' second is past the last column), in parts too;
        // the widest the kernel takes, of 128 units, and one wider, which it leaves to the
        // decomposition.
        const widest = Math.floor(256 / gates);
        const layers = [
            [1, 1, { "mask": "steps" }], [5, 7, { "mask": "steps", "reverse": true }], [16, 33, { "mask": "false" }], [widest, 40, {}],
            [8, 9, { "activation": "relu", "recurrentActivation": "linear", "scale": 0.5 }],
            [5, 13, { "mask": "steps", "parts": 4 }], [widest, 10, { "reverse": true, "parts": 3 }],
            [widest + 1, 6, { "reverse": true }], [99, 8, { "mask": "steps", "parts": 3 }], [128, 7, { "mask": "steps", "reverse": true, "parts": 3 }], [129, 3, {}]
        ];
        for (const [index, [units, steps, { mask = "none", reverse = false, activation = "tanh", recurrentActivation = "sigmoid", scale = 1, parts = 0 }]] of layers.entries()) {
            // Numbers of the layer's own, whatever the layers before it draw.
            const random = new Random(51, `recurrent ${cell} ${index}`);
            const numbers = (count, size) => Array.from({ "length": count }, () => random.normal() * size);
            const on = parts > 0 ? withTarget(device, { "stepsPerDispatch": parts }) : device;
            const { graph, ops } = newGraph();
            const width = gates * units;
            const projected = ops.input("projected", [BATCH, steps, width]);
            const recurrent = ops.input("recurrent", [units, width]);
            const bias = cell === "gru" ? [ops.input("bias", [width])] : [];
            const allowed = { "none": null, "false": ops.constant(0, [], "bool"), "steps": ops.input("mask", [BATCH, steps], "bool") }[mask];
            const result = ops[cell](projected, recurrent, ...bias, allowed, reverse, activation, recurrentActivation);
            const batch = 3;
            const feeds = {
                "projected": [numbers(batch * steps * width, scale), [batch, steps, width]],
                "recurrent": [numbers(units * width, scale / Math.sqrt(units)), [units, width]],
                ...(cell === "gru" ? { "bias": [numbers(width, scale / 2), [width]] } : {}),
                ...(mask === "steps" ? { "mask": [Array.from({ "length": batch * steps }, (_, index) => (index % 3 === 1 ? 0 : 1)), [batch, steps], "bool"] } : {})
            };
            const label = `${cell} of ${units} units over ${steps} steps (mask ${mask}, reverse ${reverse}, ${activation} and ${recurrentActivation}, parts of ${parts || steps})`;
            const kernels = kernelsOf(on, graph, { "fetches": [result] }).nodes.filter((node) => node.op === cell).map((node) => node.kernel);
            same(kernels, units <= 128 ? [gpuKernel(`${cell}.sequence`)] : [], `${label}: the kernels`);
            const [values] = await compare(on, graph, { "fetches": [result] }, feeds, { "tolerance": 1e-4 }).catch((error) => {
                throw new Error(`${label}: ${error.message}`);
            });
            check(values.every((value) => Math.abs(value) < 1000), `${label}: its values stay small, so that float32's roundings do not decide`);
        }
    }
});

add("lstmGrad and gruGrad on the GPU: a sequence's gradient in two passes, the walk back in parts too, masked or by one bool, either way, of the activations the kernel takes, of two blocks an invocation too; a layer too wide for it, its decomposition", async ({ device }) => {
    for (const cell of ["lstm", "gru"]) {
        const gates = cell === "lstm" ? 4 : 3;
        const states = cell === "lstm" ? 2 : 1;
        const widest = Math.floor(256 / gates);
        const layers = [
            [1, 1, { "mask": "steps" }], [5, 7, { "mask": "steps", "reverse": true }], [16, 33, { "mask": "false" }], [widest, 40, {}],
            [8, 9, { "activation": "relu", "recurrentActivation": "linear", "scale": 0.5 }], [3, 6, { "mask": "true", "reverse": true }],
            [5, 13, { "mask": "steps", "parts": 4 }], [widest, 10, { "reverse": true, "parts": 3 }],
            [widest + 1, 6, { "reverse": true }], [99, 8, { "mask": "steps", "parts": 3 }], [128, 7, { "mask": "steps", "reverse": true, "parts": 3 }], [129, 3, {}]
        ];
        for (const [index, [units, steps, { mask = "none", reverse = false, activation = "tanh", recurrentActivation = "sigmoid", scale = 1, parts = 0 }]] of layers.entries()) {
            // Numbers of the layer's own, whatever the layers before it draw.
            const random = new Random(52, `recurrent gradients ${cell} ${index}`);
            const numbers = (count, size) => Array.from({ "length": count }, () => random.normal() * size);
            const on = parts > 0 ? withTarget(device, { "stepsPerDispatch": parts }) : device;
            const { graph, ops } = newGraph();
            const width = gates * units;
            const projected = ops.input("projected", [BATCH, steps, width]);
            const recurrent = ops.input("recurrent", [units, width]);
            const bias = cell === "gru" ? [ops.input("bias", [width])] : [];
            const allowed = { "none": null, "true": ops.constant(1, [], "bool"), "false": ops.constant(0, [], "bool"), "steps": ops.input("mask", [BATCH, steps], "bool") }[mask];
            const result = ops[cell](projected, recurrent, ...bias, allowed, reverse, activation, recurrentActivation);
            const gradient = ops.input("gradient", [BATCH, steps, states * units]);
            const gradients = ops[`${cell}Grad`](projected, recurrent, ...bias, allowed ?? ops.constant(1, [], "bool"), result, gradient, reverse, activation, recurrentActivation);
            const batch = 3;
            const feeds = {
                "projected": [numbers(batch * steps * width, scale), [batch, steps, width]],
                "recurrent": [numbers(units * width, scale / Math.sqrt(units)), [units, width]],
                "gradient": [numbers(batch * steps * states * units, 1), [batch, steps, states * units]],
                ...(cell === "gru" ? { "bias": [numbers(width, scale / 2), [width]] } : {}),
                ...(mask === "steps" ? { "mask": [Array.from({ "length": batch * steps }, (_, index) => (index % 3 === 1 ? 0 : 1)), [batch, steps], "bool"] } : {})
            };
            const label = `${cell}Grad of ${units} units over ${steps} steps (mask ${mask}, reverse ${reverse}, ${activation} and ${recurrentActivation}, parts of ${parts || steps})`;
            const kernels = kernelsOf(on, graph, { "fetches": [gradients] }).nodes.filter((node) => node.op === `${cell}Grad`).map((node) => node.kernel);
            same(kernels, units <= 128 ? [gpuKernel(`${cell}Grad.sequence`)] : [], `${label}: the kernels`);
            const [values] = await compare(on, graph, { "fetches": [gradients] }, feeds, { "tolerance": 1e-4 }).catch((error) => {
                throw new Error(`${label}: ${error.message}`);
            });
            check(values.every((value) => Math.abs(value) < 1000), `${label}: its values stay small, so that float32's roundings do not decide`);
        }
    }
});

add("lstm and gru and their gradients on the GPU: every activation the ops take, in the kernels, as the decomposition calculates it, at its corners too", async ({ device }) => {
    // Each activation in each cell, as the layer's (beside sigmoid) and as its gates' (beside tanh) by
    // turns, the other cell the other way round; masked; at a sample's first step (where an LSTM's sums
    // are its inputs) the first units of its first gate and of its candidate at hardSigmoid's corners,
    // -3 and 3, where its gradient halves, and at 0 and -0. An elu's or a selu's candidate there at 90,
    // where exp(x) overflows float32: its gradient is the one that passes straight through, since the
    // decomposition takes its exponential of 0 there (of x, it was 0 times Infinity, NaN), and the
    // kernel's must be too. Where an activation is exp, whose cell grows as the exponential of
    // itself, no corners, and smaller weights.
    for (const [turn, cell] of ["lstm", "gru"].entries()) {
        const gates = cell === "lstm" ? 4 : 3;
        const states = cell === "lstm" ? 2 : 1;
        const [units, steps, batch] = [6, 7, 3];
        const width = gates * units;
        for (const [index, name] of SEQUENCE_ACTIVATIONS.entries()) {
            const [activation, recurrentActivation] = (index + turn) % 2 === 0 ? [name, "sigmoid"] : ["tanh", name];
            const random = new Random(53, `recurrent activations ${cell} ${activation} ${recurrentActivation}`);
            const numbers = (count, size) => Array.from({ "length": count }, () => random.normal() * size);
            const { graph, ops } = newGraph();
            const projected = ops.input("projected", [BATCH, steps, width]);
            const recurrent = ops.input("recurrent", [units, width]);
            const bias = cell === "gru" ? [ops.input("bias", [width])] : [];
            const allowed = ops.input("mask", [BATCH, steps], "bool");
            const result = ops[cell](projected, recurrent, ...bias, allowed, false, activation, recurrentActivation);
            const gradient = ops.input("gradient", [BATCH, steps, states * units]);
            const gradients = ops[`${cell}Grad`](projected, recurrent, ...bias, allowed, result, gradient, false, activation, recurrentActivation);
            const growing = activation === "exp" || recurrentActivation === "exp";
            const overflowing = ["elu", "selu"].includes(activation);
            const inputs = numbers(batch * steps * width, 0.5);
            for (const start of growing ? [] : [0, 2 * units]) {
                [-3, 3, 0, -0].forEach((value, k) => {
                    inputs[start + k] = value;
                });
            }
            if (overflowing) {
                inputs[2 * units + 4] = 90;
            }
            const feeds = {
                "projected": [inputs, [batch, steps, width]],
                "recurrent": [numbers(units * width, (growing || overflowing ? 0.1 : 0.5) / Math.sqrt(units)), [units, width]],
                "gradient": [numbers(batch * steps * states * units, 1), [batch, steps, states * units]],
                ...(cell === "gru" ? { "bias": [numbers(width, 0.25), [width]] } : {}),
                "mask": [Array.from({ "length": batch * steps }, (_, at) => (at % 3 === 1 ? 0 : 1)), [batch, steps], "bool"]
            };
            const label = `${cell} of ${activation} and ${recurrentActivation}`;
            const kernels = kernelsOf(device, graph, { "fetches": [result, gradients] }).nodes.filter((node) => node.op.startsWith(cell)).map((node) => node.kernel);
            same(kernels, [gpuKernel(`${cell}.sequence`), gpuKernel(`${cell}Grad.sequence`)], `${label}: the kernels`);
            const [values, derivatives] = await compare(device, graph, { "fetches": [result, gradients] }, feeds, { "tolerance": 1e-4 }).catch((error) => {
                throw new Error(`${label}: ${error.message}`);
            });
            check(values.every((value) => Math.abs(value) < 1e4), `${label}: its values stay small, so that float32's roundings do not decide`);
            check(!derivatives.some(Number.isNaN), `${label}: no NaN in its gradient, where exp() overflows neither`);
        }
    }
});

add("lstm and gru and their gradients on the GPU: the state's products in float16 and bfloat16, as a precision plan's layer has them, in the kernels, rounded as the decomposition rounds them", async ({ device }) => {
    // A layer of a column an invocation, masked and backwards, and one of two (99 units: the second
    // column's weights read from memory at each step), in parts, on the target's other way of reading
    // the forward kernel's weights (rounded as they are loaded, or from a copy rounded by a pass
    // before: `roundedCopy`, "vulkan"'s), so that each backend runs both; the walk back's from the
    // copy that its first pass writes rounded. A GPU sums a product in float32 where the CPU sums it
    // in float64, and calculates its activations within float32's precision: a state or a sum near a
    // tie of the 16-bit dtype may round to the value beside it, which the steps after carry. So every
    // value agrees within a few steps of the dtype, and most within float32's precision (SHARE): 99.7%
    // or more on every GPU backend, where any one of the roundings left out left 62 to 86% of a
    // bfloat16 layer's values (float16's steps are too small for most values to show it).
    const SHARE = 0.9;
    for (const cell of ["lstm", "gru"]) {
        const gates = cell === "lstm" ? 4 : 3;
        const states = cell === "lstm" ? 2 : 1;
        for (const half of ["float16", "bfloat16"]) {
            for (const [index, [units, steps, { masked = false, reverse = false, parts = 0 }]] of [[6, 7, { "masked": true, "reverse": true }], [99, 6, { "parts": 3 }]].entries()) {
                const random = new Random(54, `recurrent products ${half} ${cell} ${index}`);
                const numbers = (count, size) => Array.from({ "length": count }, () => random.normal() * size);
                const on = parts > 0 ? withTarget(device, { "stepsPerDispatch": parts, "roundedCopy": device.target.roundedCopy !== true }) : device;
                const { graph, ops } = newGraph();
                const width = gates * units;
                const batch = 3;
                const projected = ops.input("projected", [BATCH, steps, width]);
                const recurrent = ops.input("recurrent", [units, width]);
                const bias = cell === "gru" ? [ops.input("bias", [width])] : [];
                const allowed = masked ? ops.input("mask", [BATCH, steps], "bool") : ops.constant(1, [], "bool");
                const result = ops[cell](projected, recurrent, ...bias, allowed, reverse, "tanh", "sigmoid", half);
                const gradient = ops.input("gradient", [BATCH, steps, states * units]);
                const gradients = ops[`${cell}Grad`](projected, recurrent, ...bias, allowed, result, gradient, reverse, "tanh", "sigmoid", half);
                const feeds = {
                    "projected": [numbers(batch * steps * width, 0.5), [batch, steps, width]],
                    "recurrent": [numbers(units * width, 1 / Math.sqrt(units)), [units, width]],
                    "gradient": [numbers(batch * steps * states * units, 1), [batch, steps, states * units]],
                    ...(cell === "gru" ? { "bias": [numbers(width, 0.25), [width]] } : {}),
                    ...(masked ? { "mask": [Array.from({ "length": batch * steps }, (_, at) => (at % 3 === 1 ? 0 : 1)), [batch, steps], "bool"] } : {})
                };
                const label = `${cell} of ${units} units over ${steps} steps, its products in ${half}`;
                const kernels = kernelsOf(on, graph, { "fetches": [result, gradients] }).nodes.filter((node) => node.op.startsWith(cell)).map((node) => node.kernel);
                same(kernels, [gpuKernel(`${cell}.sequence`), gpuKernel(`${cell}Grad.sequence`)], `${label}: the kernels`);
                const steps16 = 8 * stepOf(half);
                const actual = await compare(on, graph, { "fetches": [result, gradients] }, feeds, { "tolerance": steps16 }).catch((error) => {
                    throw new Error(`${label}: ${error.message}`);
                });
                const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
                const expected = run(graph, { "feeds": tensors, "fetches": [result, gradients] });
                expected.forEach((tensor, fetch) => {
                    const reference = Array.from(tensor[VALUES]);
                    const close = reference.filter((value, at) => Math.abs(actual[fetch][at] - value) <= 1e-4 * Math.max(1, Math.abs(value))).length;
                    check(close >= SHARE * reference.length, `${label}: fetch ${fetch}, ${close} of ${reference.length} values within float32's precision`);
                });
                [...expected, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
            }
        }
    }
});

const dropoutKernels = () => ({ "attentionDropout": gpuKernel("attentionDropout.rows"), "attentionDropoutGrad": gpuKernel("attentionDropoutGrad.rows") });

add("attention with dropout and its gradient on the GPU: the pairs the interpreter drops, in rows of any length, also of steps that see nothing", async ({ device }) => {
    const random = new Random(47, "attentionDropout");
    // Attention's cases above, and more positions than a vec4u of bits holds (128): a step whose
    // pairs take two, with a mask that hides everything from the second sample, and under the
    // causal mask, workgroups of positions in both. Numbers from a step near 2^32.
    const { graph, fetches, feeds } = attentionGraph(random, [
        [[70, 70, 2, 16, 16], null, true],
        [[5, 7, 3, 6, 5], [BATCH, 1, 1, 7], false],
        [[9, 9, 2, 3, 2], [BATCH, 1, 9, 9], true],
        [[4, 6, 3, 4, 4], [BATCH, 3, 4, 6], false],
        [[3, 150, 1, 4, 4], [BATCH, 1, 1, 150], false],
        [[140, 140, 1, 4, 4], null, true]
    ], { "rate": 0.3, "seed": 11, "step": 2 ** 32 - 3 });
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4 });
    const kernels = new Set(kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel));
    same([...kernels].sort(), Object.values(dropoutKernels()).sort(), "the kernels");
    // Heads of 64, forced (see above), and every weight dropped or none.
    for (const rate of [0, 0.999]) {
        const wide = attentionGraph(random, [[[80, 75, 1, 64, 60], [BATCH, 1, 1, 75], true]], { rate, "seed": 2, "step": 0 });
        await compare(device, wide.graph, { "fetches": wide.fetches }, wide.feeds, { "tolerance": 1e-4, "kernels": dropoutKernels() });
    }
});

add("reductions: any axes, kept dimensions, short and long sums", async ({ device }) => {
    const random = new Random(4, "reduce");
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4, 5, 6]);
    const long = ops.input("long", [3, 1000]);
    const ints = ops.input("ints", [1000], "int32");
    const flags = ops.input("flags", [7], "bool");
    const empty = ops.input("empty", [3, 0]);
    const fetches = [
        ops.reduceSum(x), ops.reduceSum(x, [0]), ops.reduceSum(x, [1]), ops.reduceSum(x, [2]), ops.reduceSum(x, [0, 2]),
        ops.reduceSum(x, [1], true), ops.reduceMean(x, [-1]), ops.reduceMean(x),
        ops.reduceSum(long, [1]), ops.reduceSum(long), ops.reduceMean(long, [1]), ops.reduceSum(long, [0]),
        ops.reduceSum(ints), ops.reduceMean(ints), ops.reduceSum(flags),
        // A mean of nothing is NaN.
        ops.reduceMean(empty, [1]), ops.reduceSum(empty, [1])
    ];
    await compare(device, graph, { fetches }, {
        "x": [Array.from({ "length": 120 }, () => random.normal()), [4, 5, 6]],
        "long": [Array.from({ "length": 3000 }, () => random.normal()), [3, 1000]],
        "ints": [Array.from({ "length": 1000 }, () => random.below(2 ** 31)), [1000], "int32"],
        "flags": [[1, 0, 1, 1, 0, 0, 1], [7], "bool"],
        "empty": [[], [3, 0]]
    }, { "tolerance": 1e-4 });
});

add("largest values: NaN, signed zeros, integers, narrow dtypes, long rows and empty axes, bit for bit", async ({ device, plain }) => {
    const random = new Random(9, "reduceMax");
    const xValues = Array.from({ "length": 120 }, () => random.normal());
    // NaN wins in every row it is in; of two zeros, +0 is the larger.
    xValues[7] = NaN;
    xValues.splice(30, 6, -0, -0, -0, -0, -0, -0);
    xValues.splice(36, 6, -0, 0, -0, -1, -2, -3);
    const longValues = Array.from({ "length": 3000 }, () => random.normal());
    longValues[1500] = NaN;
    for (let i = 2000; i < 3000; i++) {
        longValues[i] = -1 - random.uniform();
    }
    longValues[2400] = -0;
    longValues[2700] = 0;
    // On a device that stores in 16 bits and on one that stores everything in 32.
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [4, 5, 6]);
        const long = ops.input("long", [3, 1000]);
        const ints = ops.input("ints", [1000], "int32");
        const bytes = ops.input("bytes", [2, 50], "uint8");
        const small = ops.input("small", [2, 50], "int8");
        const flags = ops.input("flags", [2, 4], "bool");
        const empty = ops.input("empty", [3, 0]);
        const emptyInts = ops.input("emptyInts", [3, 0], "int8");
        const fetches = [
            ops.reduceMax(x), ops.reduceMax(x, [0]), ops.reduceMax(x, [1]), ops.reduceMax(x, [2]), ops.reduceMax(x, [0, 2], true),
            ops.reduceMax(long, [1]), ops.reduceMax(long), ops.reduceMax(long, [0]),
            ops.reduceMax(ints), ops.reduceMax(bytes, [1]), ops.reduceMax(small, [1]), ops.reduceMax(flags, [1]),
            ops.reduceMax(ops.cast(x, "float16"), [2]), ops.reduceMax(ops.cast(x, "fp8_e4m3"), [1]), ops.reduceMax(ops.cast(small, "int4"), [1]),
            // The largest of nothing: -Infinity, and the smallest int8.
            ops.reduceMax(empty, [1]), ops.reduceMax(emptyInts, [1])
        ];
        await compare(target, graph, { fetches }, {
            "x": [xValues, [4, 5, 6]],
            "long": [longValues, [3, 1000]],
            "ints": [Array.from({ "length": 1000 }, () => random.below(2 ** 32) - 2 ** 31), [1000], "int32"],
            "bytes": [Array.from({ "length": 100 }, () => random.below(256)), [2, 50], "uint8"],
            "small": [Array.from({ "length": 100 }, () => random.below(256) - 128), [2, 50], "int8"],
            "flags": [[0, 0, 1, 0, 0, 0, 0, 0], [2, 4], "bool"],
            "empty": [[], [3, 0]],
            "emptyInts": [[], [3, 0], "int8"]
        }, { "exact": true });
    }
});

add("convolutions: conv2d, its transpose and its kernel gradient, over strides, padding and dtypes", async ({ device, plain }) => {
    const random = new Random(12, "conv");
    const geometries = [
        // height, width, kernel height and width, channels in and out, strides, padding
        [7, 7, 3, 3, 2, 4, [1, 1], "valid"], [7, 7, 3, 3, 2, 4, [1, 1], "same"], [8, 9, 3, 2, 3, 2, [2, 2], "same"],
        [9, 8, 5, 5, 1, 3, [2, 3], "valid"], [6, 6, 2, 2, 4, 4, [2, 2], "valid"], [5, 6, 4, 4, 2, 1, [1, 2], "same"],
        // The kernel gradient's sum over 3 x 24 x 20 positions: two chunks of the tiled kernel.
        [24, 20, 3, 3, 3, 5, [1, 1], "same"],
        // Sums of 288 and of 360 terms: chunks of the split kernels, forward and transposed.
        [6, 6, 3, 3, 32, 8, [1, 1], "same"], [5, 5, 3, 3, 8, 40, [2, 2], "same"],
        // The transpose's phases: a 1 x 1 kernel's rows and columns between the strides, zeros; a
        // stride of 3 and a kernel of 2, phases without taps; sums of 640 terms a phase, split.
        [7, 7, 1, 1, 4, 8, [2, 2], "same"], [8, 7, 2, 3, 4, 4, [3, 3], "valid"], [12, 12, 3, 3, 32, 160, [2, 2], "same"]
    ];
    // Every kernel, forced, and those that kernel selection prefers (with 32-bit storage). The
    // transpose's phases take strides above 1 alone.
    const tiled = { "conv2d": gpuKernel("conv2d.tiled"), "conv2dTranspose": gpuKernel("conv2dTranspose.tiled"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.tiled") };
    const direct = { "conv2d": gpuKernel("conv2d.direct"), "conv2dTranspose": gpuKernel("conv2dTranspose.direct"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.direct") };
    const split = { "conv2d": gpuKernel("conv2d.split"), "conv2dTranspose": gpuKernel("conv2dTranspose.split") };
    const phases = { "conv2dTranspose": gpuKernel("conv2dTranspose.phases") };
    for (const [target, kernels] of [[device, tiled], [device, direct], [device, split], [device, phases], [plain, {}]]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of geometries) {
            if (kernels === phases && strides.every((step) => step === 1)) {
                continue;
            }
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, height, width, inChannels]);
            const kernel = ops.input("kernel", [kernelHeight, kernelWidth, inChannels, outChannels]);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape);
            const ints = ops.input("ints", [BATCH, height, width, inChannels], "int32");
            const intKernel = ops.input("intKernel", [kernelHeight, kernelWidth, inChannels, outChannels], "int32");
            const fetches = [
                result,
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding),
                // Narrow and integer dtypes: float16 is widened to f32, int32 wraps as on the host.
                ops.conv2d(ops.cast(x, "float16"), ops.cast(kernel, "float16"), strides, padding),
                ops.conv2d(ints, intKernel, strides, padding)
            ];
            const batch = 3;
            const resultSize = batch * result.shape.slice(1).reduce((a, b) => a * b, 1);
            await compare(target, graph, { fetches }, {
                "x": [Array.from({ "length": batch * height * width * inChannels }, () => random.normal()), [batch, height, width, inChannels]],
                "kernel": [Array.from({ "length": kernelHeight * kernelWidth * inChannels * outChannels }, () => random.normal()), [kernelHeight, kernelWidth, inChannels, outChannels]],
                "gradient": [Array.from({ "length": resultSize }, () => random.normal()), [batch, ...result.shape.slice(1)]],
                "ints": [Array.from({ "length": batch * height * width * inChannels }, () => random.below(2 ** 32) - 2 ** 31), [batch, height, width, inChannels], "int32"],
                "intKernel": [Array.from({ "length": kernelHeight * kernelWidth * inChannels * outChannels }, () => random.below(2001) - 1000), [kernelHeight, kernelWidth, inChannels, outChannels], "int32"]
            }, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), kernels });
        }
    }
});

add("convolutions with dilations, groups and pads: the direct kernels take all three, the products one group", async ({ device, plain }) => {
    const random = new Random(19, "conv settings");
    const values = (count) => Array.from({ "length": count }, () => random.normal());
    const geometries = [
        // height, width, kernel height and width, channels in and out, then strides, padding,
        // dilations, groups and pads
        [9, 8, 3, 3, 4, 6, [1, 1], "same", [2, 2], 1, null],
        [10, 9, 3, 2, 3, 5, [2, 1], "valid", [1, 3], 1, [2, 1, 0, 3]],
        [6, 13, 1, 3, 4, 4, [1, 1], "valid", [1, 2], 1, [0, 0, 4, 0]],
        // Sums of 288 terms: chunks of the split kernels.
        [6, 6, 3, 3, 32, 8, [1, 1], "same", [2, 1], 1, null],
        [8, 8, 3, 3, 4, 8, [1, 1], "same", [2, 2], 2, null],
        [7, 9, 3, 3, 6, 6, [2, 1], "valid", [1, 2], 6, [1, 1, 2, 2]]
    ];
    const tiled = { "conv2d": gpuKernel("conv2d.tiled"), "conv2dTranspose": gpuKernel("conv2dTranspose.tiled"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.tiled") };
    const direct = { "conv2d": gpuKernel("conv2d.direct"), "conv2dTranspose": gpuKernel("conv2dTranspose.direct"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.direct") };
    const split = { "conv2d": gpuKernel("conv2d.split"), "conv2dTranspose": gpuKernel("conv2dTranspose.split") };
    for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, ...settings] of geometries) {
        const groups = settings[3];
        const kernelShape = [kernelHeight, kernelWidth, inChannels / groups, outChannels];
        for (const [target, kernels] of groups === 1 ? [[device, tiled], [device, direct], [device, split], [plain, {}]] : [[device, direct], [plain, {}]]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, height, width, inChannels]);
            const kernel = ops.input("kernel", kernelShape);
            const result = ops.conv2d(x, kernel, ...settings);
            const gradient = ops.input("gradient", result.shape);
            const fetches = [
                result,
                // conv2dBias, where no kernel is forced.
                ops.relu(ops.add(ops.conv2d(ops.mul(x, 0.5), kernel, ...settings), ops.input("bias", [outChannels]))),
                ops.conv2dTranspose(gradient, kernel, [height, width], ...settings),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], ...settings)
            ];
            const batch = 2;
            const resultShape = [batch, ...result.shape.slice(1)];
            const feeds = {
                "x": [values(batch * height * width * inChannels), [batch, height, width, inChannels]],
                "kernel": [values(kernelShape.reduce((a, b) => a * b, 1)), kernelShape],
                "bias": [values(outChannels), [outChannels]],
                "gradient": [values(resultShape.reduce((a, b) => a * b, 1)), resultShape]
            };
            await compare(target, graph, { fetches }, feeds, { "tolerance": 1e-4, kernels });
            if (groups > 1) {
                // A grouped convolution runs directly; but a depthwise one, where no kernel is
                // forced, takes runs of positions forward and, at a stride of 1, transposed
                // (shaders/depthwise-conv.js), and partial sums for its kernel gradient
                // (shaders/depthwise.js); its conv2dBias, which no case forces, runs of positions.
                const depthwise = inChannels === groups;
                const free = Object.keys(kernels).length === 0;
                const plan = kernelsOf(target, graph, { fetches }, batch, kernels).nodes.map((node) => node.kernel).filter((name) => name.includes(".conv2d"));
                const runs = (name) => name.includes(".conv2dBias.") || (free && (!name.includes(".conv2dTranspose.") || settings[0].every((step) => step === 1)));
                check(plan.length === 4 && plan.every((name) => name.endsWith(depthwise && runs(name) ? ".depthwise" : ".direct")), `grouped: ${plan.join(", ")}`);
            }
        }
    }
});

add("a depthwise convolution's kernel gradient as partial sums: strides, dilations, pads, multipliers, taps up to 7 x 7, channels in blocks, positions in chunks", async ({ device, plain }) => {
    const random = new Random(20, "depthwise");
    const values = (count) => Array.from({ "length": count }, () => random.normal());
    const geometries = [
        // height, width, kernel height and width, channels, their multiplier, then strides,
        // padding, dilations and pads
        [12, 10, 3, 3, 6, 1, [1, 1], "same", [1, 1], null],
        // Channels in two blocks (32 and 8), 49 taps.
        [15, 17, 7, 7, 40, 1, [1, 1], "same", [1, 1], null],
        [16, 16, 5, 5, 8, 2, [2, 2], "valid", [1, 1], null],
        [11, 13, 3, 3, 12, 1, [2, 1], "valid", [2, 2], [1, 2, 0, 3]],
        // Many positions of few channels: several chunks, and lanes of a workgroup each.
        [40, 40, 3, 3, 3, 1, [1, 1], "same", [1, 1], null]
    ];
    const depthwise = { "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.depthwise") };
    for (const [height, width, kernelHeight, kernelWidth, channels, multiplier, ...settings] of geometries) {
        const outChannels = channels * multiplier;
        const [strides, padding, dilations, pads] = settings;
        for (const [target, kernels] of [[device, depthwise], [device, {}], [plain, {}]]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, height, width, channels]);
            const kernel = ops.input("kernel", [kernelHeight, kernelWidth, 1, outChannels]);
            const result = ops.conv2d(x, kernel, strides, padding, dilations, channels, pads);
            const gradient = ops.input("gradient", result.shape);
            const size = [kernelHeight, kernelWidth];
            const fetches = [
                ops.conv2dKernelGradient(x, gradient, size, strides, padding, dilations, channels, pads),
                ops.conv2dKernelGradient(ops.cast(x, "float16"), ops.cast(gradient, "float16"), size, strides, padding, dilations, channels, pads)
            ];
            const batch = 2;
            const resultShape = [batch, ...result.shape.slice(1)];
            await compare(target, graph, { fetches }, {
                "x": [values(batch * height * width * channels), [batch, height, width, channels]],
                "kernel": [values(kernelHeight * kernelWidth * outChannels), [kernelHeight, kernelWidth, 1, outChannels]],
                "gradient": [values(resultShape.reduce((a, b) => a * b, 1)), resultShape]
            }, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), kernels });
            if (target === device && Object.keys(kernels).length === 0) {
                const plan = kernelsOf(target, graph, { fetches }, batch).nodes.map((node) => node.kernel).filter((name) => name.includes(".conv2dKernelGradient"));
                check(plan.length === 2 && plan.every((name) => name.endsWith(".depthwise")), `chosen: ${plan.join(", ")}`);
            }
        }
    }
    // More than 64 taps, whose sums would not fit registers, stay with the direct kernel.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 12, 12, 4]);
    const gradient = ops.input("gradient", [BATCH, 12, 12, 4]);
    const plan = kernelsOf(device, graph, { "fetches": [ops.conv2dKernelGradient(x, gradient, [9, 9], [1, 1], "same", [1, 1], 4, null)] }, 2).nodes.map((node) => node.kernel);
    check(plan.some((name) => name.endsWith(".conv2dKernelGradient.direct")), `9 x 9 taps: ${plan.join(", ")}`);
});

add("a depthwise convolution's kernel gradient adds nothing of the padding: an infinite gradient beside it leaves the taps that read the padding finite", async ({ device }) => {
    // A run of positions at the image's edge tests each column it reads, and a row that its runs
    // do not divide (17 positions: runs of 8, the last of one) leaves out the positions past its
    // end: what they skip must add no product, since 0 times an infinite gradient would add NaN.
    const depthwise = { "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.depthwise") };
    for (const width of [16, 17]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 5, width, 2]);
        const gradient = ops.input("gradient", [BATCH, 5, width, 2]);
        const fetches = [ops.conv2dKernelGradient(x, gradient, [3, 3], [1, 1], "same", [1, 1], 2, null)];
        const size = 5 * width * 2;
        const xs = Array.from({ "length": size }, (_, i) => (i % 7) / 4 + 0.5);
        const gradients = Array.from({ "length": size }, (_, i) => ((i * 5) % 11) / 8 - 0.6);
        // The first position of the first row (channel 0) and its last (channel 1): of their taps,
        // those above and to the left (or right) read the padding, and stay finite.
        gradients[0] = Infinity;
        gradients[(width - 1) * 2 + 1] = -Infinity;
        await compare(device, graph, { fetches }, { "x": [xs, [1, 5, width, 2]], "gradient": [gradients, [1, 5, width, 2]] }, { "tolerance": 1e-4, "kernels": depthwise });
    }
});

add("a depthwise convolution forward and transposed, a run of positions an invocation: runs that divide the row and that do not, strides, dilations, pads, multipliers, taps up to 7 x 7, the bias and dtypes", async ({ device, plain }) => {
    const random = new Random(21, "depthwise runs");
    const values = (count) => Array.from({ "length": count }, () => random.normal());
    const geometries = [
        // height, width, kernel height and width, channels, their multiplier, then strides,
        // padding, dilations and pads
        // ConvNeXt's 7 x 7: rows of 56 (runs of 8) and of 14 (of 7), and one of 13 that no run divides.
        [6, 56, 7, 7, 4, 1, [1, 1], "same", [1, 1], null],
        [14, 14, 7, 7, 5, 1, [1, 1], "same", [1, 1], null],
        [5, 13, 3, 3, 3, 1, [1, 1], "valid", [1, 1], null],
        // MobileNet's: a stride of 2 with a multiplier of 2; dilations with pads by positions; a
        // row shorter than a run.
        [9, 12, 3, 3, 6, 2, [2, 2], "same", [1, 1], null],
        [8, 10, 5, 3, 4, 1, [1, 1], "valid", [2, 2], [1, 2, 3, 0]],
        [4, 3, 3, 3, 2, 1, [1, 1], "same", [1, 1], null]
    ];
    const depthwise = { "conv2d": gpuKernel("conv2d.depthwise"), "conv2dTranspose": gpuKernel("conv2dTranspose.depthwise") };
    for (const [height, width, kernelHeight, kernelWidth, channels, multiplier, ...settings] of geometries) {
        const outChannels = channels * multiplier;
        const kernelShape = [kernelHeight, kernelWidth, 1, outChannels];
        // The kernel takes the transposed convolution of one channel a group on both sides, at a stride of 1.
        const transposes = multiplier === 1 && settings[0].every((step) => step === 1);
        for (const [target, kernels] of [[device, depthwise], [device, {}], [plain, {}]]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, height, width, channels]);
            const kernel = ops.input("kernel", kernelShape);
            const result = ops.conv2d(x, kernel, settings[0], settings[1], settings[2], channels, settings[3]);
            const gradient = ops.input("gradient", result.shape);
            const ints = ops.input("ints", [BATCH, height, width, channels], "int32");
            const intKernel = ops.input("intKernel", kernelShape, "int32");
            const conv = (image, weights) => ops.conv2d(image, weights, settings[0], settings[1], settings[2], channels, settings[3]);
            const transpose = (g, weights) => ops.conv2dTranspose(g, weights, [height, width], settings[0], settings[1], settings[2], channels, settings[3]);
            const fetches = [
                result,
                // conv2dBias, of the rewrite, where no kernel is forced.
                ops.relu(ops.add(conv(ops.mul(x, 0.5), kernel), ops.input("bias", [outChannels]))),
                conv(ops.cast(x, "float16"), ops.cast(kernel, "float16")),
                conv(ops.cast(x, "bfloat16"), ops.cast(kernel, "bfloat16")),
                // int32 wraps as on the host.
                conv(ints, intKernel),
                ...(transposes ? [transpose(gradient, kernel), transpose(ops.cast(gradient, "bfloat16"), ops.cast(kernel, "bfloat16"))] : [])
            ];
            const batch = 2;
            const resultShape = [batch, ...result.shape.slice(1)];
            await compare(target, graph, { fetches }, {
                "x": [values(batch * height * width * channels), [batch, height, width, channels]],
                "kernel": [values(kernelHeight * kernelWidth * outChannels), kernelShape],
                "bias": [values(outChannels), [outChannels]],
                "gradient": [values(resultShape.reduce((a, b) => a * b, 1)), resultShape],
                "ints": [Array.from({ "length": batch * height * width * channels }, () => random.below(2 ** 32) - 2 ** 31), [batch, height, width, channels], "int32"],
                "intKernel": [Array.from({ "length": kernelHeight * kernelWidth * outChannels }, () => random.below(2001) - 1000), kernelShape, "int32"]
            }, { "tolerance": (dtype) => (dtype === "float32" ? 1e-4 : 1e-2), kernels });
            if (target === device && Object.keys(kernels).length === 0) {
                const plan = kernelsOf(target, graph, { fetches }, batch).nodes.map((node) => node.kernel).filter((name) => /\.conv2d(Bias|Transpose)?\./.test(name));
                check(plan.length === fetches.length && plan.every((name) => name.endsWith(".depthwise")), `chosen: ${plan.join(", ")}`);
            }
        }
    }
    // The padding adds nothing: an infinite weight gives NaN or an infinity only where a tap
    // reads it in the image, as the interpreter has it, and not where it falls in the padding
    // (0 times infinity), at the edges' runs and between them (rows of 20, runs of 5).
    const kernelShape = [3, 3, 1, 2];
    for (const [target, kernels] of [[device, depthwise], [plain, {}]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 4, 20, 2]);
        const kernel = ops.input("kernel", kernelShape);
        const fetches = [ops.conv2d(x, kernel, [1, 1], "same", [1, 1], 2, null), ops.conv2dTranspose(x, kernel, [4, 20], [1, 1], "same", [1, 1], 2, null)];
        const weights = values(18);
        weights[0] = Infinity;
        weights[11] = -Infinity;
        await compare(target, graph, { fetches }, {
            "x": [values(160).map((value, k) => (k % 7 === 0 ? 0 : value)), [1, 4, 20, 2]],
            "kernel": [weights, kernelShape]
        }, { "tolerance": 1e-4, kernels });
    }
});

add("tiled products with blocks of several results per invocation: matmul, dense, quantizedMatmul, the convolutions", async ({ device }) => {
    // These products are too small for blocks on a real device, which keeps a small product in
    // single results, so that it makes enough workgroups. A device that asks for one workgroup
    // gives each product the largest blocks its sizes allow: 4 from 64 on, 2 from 32 on.
    same(blockingOf(100, 70, 1, device.target.parallelWorkgroups), { "rows": 1, "columns": 1 }, "blocks of 100 x 70 on the device");
    same(blockingOf(100, 70, 1, 1), { "rows": 4, "columns": 4 }, "blocks of 100 x 70");
    same(blockingOf(33, 40, 1, 1), { "rows": 2, "columns": 2 }, "blocks of 33 x 40");
    // A resource of the backend the cases run on, whose device's target asks for one workgroup.
    const blocks = await gw.backend.addResource({ "backend": gpuBackend.name });
    const blocky = getResource(blocks).device;
    blocky.target = Object.freeze({ ...blocky.target, "parallelWorkgroups": 1 });
    const random = new Random(34, "blocks");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const integers = (count, bits) => Array.from({ "length": count }, () => random.below(2 ** bits) - 2 ** (bits - 1));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    try {
        // Partial tiles along both dimensions and the sum, and a batch of products.
        for (const [aShape, bShape] of [[[100, 50], [50, 70]], [[33, 17], [17, 40]], [[2, 300], [300, 40]], [[130, 20], [20, 3]], [[3, 70, 9], [3, 9, 40]]]) {
            const { graph, ops } = newGraph();
            await compare(blocky, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
                "a": [numbers(count(aShape)), aShape],
                "b": [numbers(count(bShape)), bShape]
            }, { "tolerance": 1e-4 });
        }
        // A Dense layer (the bias and relu applied as each result is stored), int32 products,
        // which wrap exactly, and products of codes, rescaled by row and column.
        {
            const { graph, ops } = newGraph();
            const x = ops.mul(ops.input("x", [BATCH, 20]), 1.5);
            const fetches = [
                ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [20, 70])), ops.input("bias", [70]))),
                ops.matmul(ops.input("ints", [BATCH, 20], "int32"), ops.input("intKernel", [20, 33], "int32")),
                ops.quantizedMatmul(ops.input("codes", [BATCH, 20], "int8"), ops.input("rows", [BATCH, 1]), ops.input("kernelCodes", [20, 40], "int4"), ops.input("columns", [40]))
            ];
            await compare(blocky, graph, { fetches }, {
                "x": [numbers(70 * 20), [70, 20]],
                "kernel": [numbers(20 * 70), [20, 70]],
                "bias": [numbers(70), [70]],
                "ints": [integers(70 * 20, 32), [70, 20], "int32"],
                "intKernel": [integers(20 * 33, 32), [20, 33], "int32"],
                "codes": [integers(70 * 20, 8), [70, 20], "int8"],
                "rows": [numbers(70), [70, 1]],
                "kernelCodes": [integers(20 * 40, 4), [20, 40], "int4"],
                "columns": [numbers(40), [40]]
            }, { "tolerance": 1e-5 });
            const kernels = kernelsOf(blocky, graph, { fetches }, 70).nodes.map((node) => node.kernel);
            for (const name of [gpuKernel("dense.tiled"), gpuKernel("matmul.tiled"), gpuKernel("quantizedMatmul.tiled")]) {
                check(kernels.includes(name), `${name}: ${kernels.join(", ")}`);
            }
        }
        // The convolutions, each with blocks of rows and of columns somewhere: the image read
        // along k (conv2d, its transpose) and along m (the kernel gradient), the kernel along n
        // (conv2d) and along k (the transpose). conv2d is tiled by preference: forced, it would stay
        // out of the rewrite to conv2dBias.
        const tiled = { "conv2dBias": gpuKernel("conv2dBias.tiled"), "conv2dTranspose": gpuKernel("conv2dTranspose.tiled"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.tiled") };
        for (const [height, width, size, inChannels, outChannels, strides, padding] of [[7, 7, 3, 4, 40, [1, 1], "same"], [6, 6, 3, 33, 5, [2, 2], "same"], [5, 5, 3, 8, 64, [1, 1], "valid"]]) {
            const { graph, ops } = newGraph();
            const x = ops.mul(ops.input("x", [BATCH, height, width, inChannels]), 1);
            const kernel = ops.input("kernel", [size, size, inChannels, outChannels]);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape);
            const fetches = [
                result,
                ops.relu(ops.add(ops.conv2d(ops.mul(x, 0.5), kernel, strides, padding), ops.input("bias", [outChannels]))),
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [size, size], strides, padding)
            ];
            await compare(blocky, graph, { fetches }, {
                "x": [numbers(3 * height * width * inChannels), [3, height, width, inChannels]],
                "kernel": [numbers(size * size * inChannels * outChannels), [size, size, inChannels, outChannels]],
                "bias": [numbers(outChannels), [outChannels]],
                "gradient": [numbers(3 * count(result.shape.slice(1))), [3, ...result.shape.slice(1)]]
            }, { "tolerance": 1e-4, "kernels": tiled });
            const kernels = kernelsOf(blocky, graph, { fetches }, 3, tiled).nodes.map((node) => node.kernel);
            check([gpuKernel("conv2d.tiled"), ...Object.values(tiled)].every((name) => kernels.includes(name)), `the tiled convolutions: ${kernels.join(", ")}`);
        }
    } finally {
        await gw.backend.removeResource(blocks);
    }
});

add("gathering and joining: gather, scatterAdd, concat and slice, over dtypes and bad indices", async ({ device, plain }) => {
    const random = new Random(10, "gathering");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 4);
    for (const target of [device, plain]) {
        for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
            const { graph, ops } = newGraph();
            const table = ops.input("table", [6, 3], dtype);
            // Indices that name no row: negative, and not below the number of rows.
            const indices = ops.input("indices", [BATCH, 4], "int32");
            const small = ops.input("small", [BATCH, 4], "uint16");
            const values = ops.input("values", [BATCH, 4, 3], dtype);
            const x = ops.input("x", [BATCH, 5], dtype);
            const fetches = [
                ops.gather(table, indices),
                ops.gather(table, small),
                ops.scatterAdd(indices, values, 6),
                ops.scatterAdd(small, values, 6),
                ops.concat([x, ops.slice(x, 1, 1, 3), x], -1),
                ops.slice(x, 1, 2, 3)
            ];
            await compare(target, graph, { fetches }, {
                "table": [numbers(18), [6, 3], dtype],
                "indices": [[5, -1, 0, 6, 2, 2, 7, -3], [2, 4], "int32"],
                "small": [[0, 1, 5, 9, 3, 3, 3, 4], [2, 4], "uint16"],
                "values": [numbers(24), [2, 4, 3], dtype],
                "x": [numbers(10), [2, 5], dtype]
            }, { "tolerance": stepOf });
        }
    }
    // A concat of more inputs than a kernel can bind copies one input at a time.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const many = Array.from({ "length": device.maxBindings + 3 }, (_, index) => ops.add(x, index));
    const results = await compare(device, graph, { "fetches": [ops.concat(many, 1)] }, { "x": [[1, 2, 3, 4], [2, 2]] }, { "exact": true });
    check(results[0].length === 4 * many.length, "every input is in the result");
    check(kernelsOf(device, graph, { "fetches": [ops.concat(many, 1)] }).nodes.some((node) => node.kernel === gpuKernel("concat.copy")), "the concat runs on the GPU");
});

add("argSort: a bitonic network on the GPU, rows in workgroup memory, several to a workgroup, and longer ones in passes", async ({ device, plain }) => {
    const random = new Random(12, "argSort");
    // Rows of three (many to a workgroup), of 300 along an inner axis, longer than any workgroup's
    // memory (9,000 and 5,000 positions), and the batch dimension: whole quarters, so that many tie.
    const shapes = [[[BATCH, 3], [37, 3], 1, false], [[3, 300, 2], [3, 300, 2], 1, true], [[2, 9000], [2, 9000], -1, false], [[5000], [5000], 0, true]];
    for (const target of [device, plain]) {
        // float64 where the device holds it ("vulkan" with the feature, "cuda"), in workgroup memory too.
        for (const dtype of ["float32", "int32", "float16", "uint8", ...(target.target.float64 === true ? ["float64"] : [])]) {
            for (const [shape, feed, axis, descending] of shapes) {
                const { graph, ops } = newGraph();
                const x = ops.input("x", shape, dtype);
                const fetches = [ops.argSort(x, axis, descending), ops.topK(x, 3, axis, false)];
                const kernels = kernelsOf(target, graph, { fetches }, feed[0]).nodes.filter((node) => node.op === "argSort").map((node) => node.kernel);
                // One node where the two sorts go the same way: the program merges them.
                check(kernels.length === (descending ? 2 : 1) && kernels.every((kernel) => kernel === gpuKernel("argSort.bitonic")), `argSort of ${dtype} runs on the GPU, not ${kernels}`);
                const size = feed.reduce((product, each) => product * each, 1);
                await compare(target, graph, { fetches }, { "x": [Array.from({ "length": size }, () => random.below(40) / 4 - 3), feed, dtype] }, { "exact": true });
            }
        }
    }
});

add("scatterAdd along lists of each row's indices: the direct kernel's results, over dtypes, bad indices and rows named often", async ({ device, plain }) => {
    const random = new Random(101, "listed");
    const listed = { "scatterAdd": gpuKernel("scatterAdd.listed") };
    const direct = { "scatterAdd": gpuKernel("scatterAdd.direct") };
    const [rows, width, positions] = [300, 5, 700];
    // Rows named many times, some never, and indices that name no row (-1, -2, rows, rows + 1).
    const indices = Array.from({ "length": positions }, (_, p) => (p % 9 === 0 ? 7 : random.below(rows + 4) - 2));
    const small = indices.map((index) => Math.max(index, 0));
    for (const target of [device, plain]) {
        // Every dtype whose sums the GPU adds up (a saturating packed integer's are the host's).
        for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool"]) {
            const { graph, ops } = newGraph();
            const values = ops.input("values", [BATCH, positions / 2, width], dtype);
            const fetches = [
                ops.scatterAdd(ops.input("indices", [BATCH, positions / 2], "int32"), values, rows),
                ops.scatterAdd(ops.input("small", [BATCH, positions / 2], "uint16"), values, rows)
            ];
            const feeds = {
                "indices": [indices, [2, positions / 2], "int32"],
                "small": [small, [2, positions / 2], "uint16"],
                "values": [Array.from({ "length": positions * width }, () => random.normal() * 4), [2, positions / 2, width], dtype]
            };
            const along = await compare(target, graph, { fetches }, feeds, { "tolerance": (type) => 40 * stepOf(type), "kernels": listed });
            // The additions of a row are those of the direct kernel, in its order: the same bits.
            const directly = await compare(target, graph, { fetches }, feeds, { "tolerance": (type) => 40 * stepOf(type), "kernels": direct });
            same(along, directly, `${dtype}: the listed kernel's results are the direct kernel's`);
        }
    }
    // Kernel selection takes the lists where the direct kernel would look at many indices, and not for a small table.
    for (const [tableRows, count, name] of [[rows, positions, gpuKernel("scatterAdd.listed")], [6, 8, gpuKernel("scatterAdd.direct")]]) {
        const { graph, ops } = newGraph();
        const result = ops.scatterAdd(ops.input("indices", [count], "int32"), ops.input("values", [count, width]), tableRows);
        const kernels = kernelsOf(device, graph, { "fetches": [result] }).nodes.map((node) => node.kernel);
        check(kernels.includes(name), `${tableRows} rows of ${count} indices: ${kernels.join(", ")}`);
    }
    // No indices at all: a table of zeros.
    const { graph, ops } = newGraph();
    const empty = ops.scatterAdd(ops.input("indices", [0], "int32"), ops.input("values", [0, 3]), 4);
    await compare(device, graph, { "fetches": [empty] }, { "indices": [[], [0], "int32"], "values": [[], [0, 3]] }, { "exact": true, "kernels": listed });
});

add("picking along an axis and the ops made of it: indexSelect, indexAdd, flip, roll, pad, tile, repeat, stack, oneHot, over dtypes and bad indices", async ({ device, plain }) => {
    const random = new Random(11, "picking");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 4);
    for (const target of [device, plain]) {
        for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, 3, 4], dtype);
            // Indices that name no slice: negative, and not below the axis's size.
            const indices = ops.input("indices", [6], "int32");
            const small = ops.input("small", [5], "uint16");
            const fetches = [
                ops.indexSelect(x, indices, 1),
                ops.indexSelect(x, small, -1),
                ops.indexAdd(ops.indexSelect(x, indices, 2), indices, 2, 5),
                ops.indexAdd(ops.indexSelect(x, small, 1), small, 1, 4),
                ops.flip(x, [1, 2]),
                ops.roll(x, 5, 2),
                ...["constant", "reflect", "replicate", "circular"].map((mode) => ops.pad(x, [0, 0, 2, 1, 5, 0], mode, 1)),
                ops.tile(x, [1, 2, 3]),
                ops.repeat(x, 2, 1),
                ops.stack([x, ops.flip(x, [1])], 2),
                ops.oneHot(indices, 4, dtype)
            ];
            await compare(target, graph, { fetches }, {
                "x": [numbers(24), [2, 3, 4], dtype],
                "indices": [[2, -1, 0, 3, 2, 9], [6], "int32"],
                "small": [[3, 0, 7, 1, 1], [5], "uint16"]
            }, { "tolerance": stepOf });
        }
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3, 4]);
    const fetches = [ops.pad(x, [0, 0, 1, 1, 1, 1], "reflect"), ops.indexAdd(x, ops.input("indices", [4], "int32"), 2, 6)];
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check([gpuKernel("indexSelect.direct"), gpuKernel("indexAdd.direct")].every((name) => kernels.includes(name)), `they run on the GPU: ${kernels.join(", ")}`);
});

add("indexAdd along lists of each slice's indices: the direct kernel's results, over dtypes, axes, bad indices and slices named often", async ({ device, plain }) => {
    const random = new Random(103, "listed slices");
    const listed = { "indexAdd": gpuKernel("indexAdd.listed") };
    const direct = { "indexAdd": gpuKernel("indexAdd.direct") };
    const [size, count, inner] = [90, 400, 3];
    // Slices named many times, some never, and indices that name no slice (-1, -2, size, size + 1).
    const indices = Array.from({ "length": count }, (_, p) => (p % 9 === 0 ? 7 : random.below(size + 4) - 2));
    const small = indices.map((index) => Math.max(index, 0));
    for (const target of [device, plain]) {
        // Every dtype whose sums the GPU adds up (a saturating packed integer's are the host's).
        for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool"]) {
            const { graph, ops } = newGraph();
            const middle = ops.input("middle", [BATCH, count, inner], dtype);
            const last = ops.input("last", [BATCH, inner, count], dtype);
            const fetches = [
                ops.indexAdd(middle, ops.input("indices", [count], "int32"), 1, size),
                ops.indexAdd(last, ops.input("small", [count], "uint16"), -1, size)
            ];
            const feeds = {
                "indices": [indices, [count], "int32"],
                "small": [small, [count], "uint16"],
                "middle": [Array.from({ "length": 2 * count * inner }, () => random.normal() * 4), [2, count, inner], dtype],
                "last": [Array.from({ "length": 2 * count * inner }, () => random.normal() * 4), [2, inner, count], dtype]
            };
            const along = await compare(target, graph, { fetches }, feeds, { "tolerance": (type) => 40 * stepOf(type), "kernels": listed });
            // The additions of a slice are those of the direct kernel, in its order: the same bits.
            const directly = await compare(target, graph, { fetches }, feeds, { "tolerance": (type) => 40 * stepOf(type), "kernels": direct });
            same(along, directly, `${dtype}: the listed kernel's results are the direct kernel's`);
        }
    }
    // Kernel selection takes the lists where the direct kernel would look at many indices, and not for few.
    for (const [slices, positions, name] of [[size, 4096, gpuKernel("indexAdd.listed")], [6, 4, gpuKernel("indexAdd.direct")]]) {
        const { graph, ops } = newGraph();
        const result = ops.indexAdd(ops.input("values", [BATCH, positions, inner]), ops.input("indices", [positions], "int32"), 1, slices);
        const kernels = kernelsOf(device, graph, { "fetches": [result] }).nodes.map((node) => node.kernel);
        check(kernels.includes(name), `${slices} slices of ${positions} indices: ${kernels.join(", ")}`);
    }
    // No indices at all: zeros.
    const { graph, ops } = newGraph();
    const empty = ops.indexAdd(ops.input("values", [BATCH, 0, 3]), ops.input("indices", [0], "int32"), 1, 4);
    await compare(device, graph, { "fetches": [empty] }, { "indices": [[], [0], "int32"], "values": [[], [2, 0, 3]] }, { "exact": true, "kernels": listed });
});

add("indexMax along lists of each place's indices and directly: the reference's bits, over dtypes, with NaN, -0, ties, places no index names and bad indices", async ({ device, plain }) => {
    const random = new Random(104, "listed largest");
    const listed = { "indexMax": gpuKernel("indexMax.listed") };
    const direct = { "indexMax": gpuKernel("indexMax.direct") };
    const [size, count, inner] = [90, 400, 3];
    // Places named many times, some never (which keep the dtype's smallest value), and indices that
    // name no place (-1, -2, size, size + 1).
    const indices = Array.from({ "length": count }, (_, p) => (p % 9 === 0 ? 7 : random.below(size + 4) - 2));
    const small = indices.map((index) => Math.max(index, 0));
    // Quarters, so that many tie, with NaN and -0 among them (an integer dtype holds them as 0).
    const valuesOf = (length) => Array.from({ "length": length }, (_, n) => (n % 37 === 5 ? NaN : n % 11 === 3 ? -0 : random.below(40) / 4 - 5));
    for (const target of [device, plain]) {
        // float64 where the device holds it ("vulkan" with the feature, "cuda").
        for (const dtype of ["float32", "int32", "uint8", "int8", "int16", "float16", "bfloat16", "fp8_e4m3", "int4", "bool", ...(target.target.float64 === true ? ["float64"] : [])]) {
            const { graph, ops } = newGraph();
            const middle = ops.input("middle", [BATCH, count, inner], dtype);
            const last = ops.input("last", [BATCH, inner, count], dtype);
            const fetches = [
                ops.indexMax(middle, ops.input("indices", [count], "int32"), 1, size),
                ops.indexMax(last, ops.input("small", [count], "uint16"), -1, size)
            ];
            const feeds = {
                "indices": [indices, [count], "int32"],
                "small": [small, [count], "uint16"],
                "middle": [valuesOf(2 * count * inner), [2, count, inner], dtype],
                "last": [valuesOf(2 * count * inner), [2, inner, count], dtype]
            };
            // A largest is one of the values, or the smallest: the reference's bits, NaN and -0 too.
            const along = await compare(target, graph, { fetches }, feeds, { "exact": true, "kernels": listed });
            const directly = await compare(target, graph, { fetches }, feeds, { "exact": true, "kernels": direct });
            same(along, directly, `${dtype}: the listed kernel's results are the direct kernel's`);
        }
    }
    // Kernel selection takes the lists where the direct kernel would look at many indices, as indexAdd's.
    for (const [slices, positions, name] of [[size, 4096, gpuKernel("indexMax.listed")], [6, 4, gpuKernel("indexMax.direct")]]) {
        const { graph, ops } = newGraph();
        const result = ops.indexMax(ops.input("values", [BATCH, positions, inner]), ops.input("indices", [positions], "int32"), 1, slices);
        const kernels = kernelsOf(device, graph, { "fetches": [result] }).nodes.map((node) => node.kernel);
        check(kernels.includes(name), `${slices} slices of ${positions} indices: ${kernels.join(", ")}`);
    }
    // No indices at all: the smallest value everywhere.
    const { graph, ops } = newGraph();
    const empty = ops.indexMax(ops.input("values", [BATCH, 0, 3]), ops.input("indices", [0], "int32"), 1, 4);
    await compare(device, graph, { "fetches": [empty] }, { "indices": [[], [0], "int32"], "values": [[], [2, 0, 3]] }, { "exact": true, "kernels": listed });
});

add("argMax, cumulativeSum, the reductions made of reduceMax and normal random numbers, over dtypes, with NaN, -0, infinities and ties", async ({ device, plain }) => {
    const random = new Random(12, "scans");
    const special = [NaN, -0, 0, Infinity, -Infinity];
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(6) === 0 ? special[random.below(5)] : Math.round(random.normal() * 3)));
    for (const target of [device, plain]) {
        for (const dtype of ["float32", "int32", "uint32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, 3, 4], dtype);
            // A GPU need not keep NaN and infinities through arithmetic (WGSL may assume there are none),
            // as for reduceSum: sums and exp see finite values, the ops that test bits all of them.
            const finite = ops.select(ops.isFinite(x), x, ops.constant(0, [], dtype));
            const fetches = [
                ops.argMax(x), ops.argMax(x, 1, true), ops.argMin(x, 2), ops.argMin(x, 0),
                ops.reduceMin(x, [2]), ops.reduceAny(x, [2]), ops.reduceAll(x, [1]), ops.logSumExp(finite, [2]),
                ...[[false, false], [true, false], [false, true], [true, true]].map(([exclusive, reverse]) => ops.cumulativeSum(finite, 2, exclusive, reverse)),
                ops.cumulativeSum(finite, 1)
            ];
            await compare(target, graph, { fetches }, { "x": [numbers(24), [2, 3, 4], dtype] }, { "tolerance": stepOf });
        }
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3, 400]);
    const step = ops.input("step", [], "uint32");
    const fetches = [ops.argMax(x), ops.cumulativeSum(ops.select(ops.isNaN(x), ops.constant(0, []), x), 2, true), ops.randomNormal(step, [BATCH, 1000], 7, "gpu")];
    // Long rows of whole numbers, whose sums float32 holds exactly, and one NaN, which argMax finds
    // and the sums do not see.
    const whole = Array.from({ "length": 2400 }, (_, i) => (i === 1500 ? NaN : Math.round(random.normal() * 3)));
    const feeds = { "x": [whole, [2, 3, 400]], "step": [[5], [], "uint32"] };
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5 });
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check([gpuKernel("argMax.rows"), gpuKernel("cumulativeSum.rows"), gpuKernel("randomUniform.philox")].every((name) => kernels.includes(name)), `they run on the GPU: ${kernels.join(", ")}`);
});

add("resample with every filter, its transpose and resize, over dtypes, up and down; its table goes to the GPU once", async ({ device, plain }) => {
    const random = new Random(14, "resample");
    const numbers = (count) => Array.from({ "length": count }, (_, i) => (i % 13 === 0 ? -0 : Math.round(random.normal() * 12) / 4));
    const methods = ["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"];
    for (const target of [device, plain]) {
        for (const dtype of ["float32", "float16", "fp8_e4m3", "int32", "uint8", "bool", "int4"]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, 5, 6, 2], dtype);
            const fetches = methods.flatMap((method) => [ops.resample(x, 1, 9, method), ops.resample(x, 2, 4, method, false), ops.resample(x, 1, 3, method, true, true), ops.resize(x, [3, 13], method)]);
            await compare(target, graph, { fetches }, { "x": [numbers(120), [2, 5, 6, 2], dtype] }, { "tolerance": stepOf });
        }
    }
    // Images of more elements than a workgroup has invocations; nearest copies NaN, infinities and -0.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 40, 48, 3]);
    const fetches = [ops.resize(x, [17, 100], "lanczos3"), ops.resample(x, 2, 7, "area"), ops.resample(x, 1, 64, "cubic", true, true), ops.resize(x, [80, 30], "nearest")];
    const image = Array.from({ "length": 11520 }, (_, i) => [NaN, Infinity, -Infinity, -0][i % 997] ?? random.normal());
    const finite = image.map((value) => (Number.isFinite(value) ? value : 0));
    await compare(device, graph, { "fetches": fetches.slice(0, 3) }, { "x": [finite, [2, 40, 48, 3]] }, { "tolerance": 1e-5 });
    await compare(device, graph, { "fetches": fetches.slice(3) }, { "x": [image, [2, 40, 48, 3]] }, { "tolerance": 0 });
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    // Two for each resize, and one each for the two resamples.
    check(kernels.filter((name) => name === gpuKernel("resample.taps")).length === 6, `they run on the GPU: ${kernels.join(", ")}`);
});

add("random numbers on the GPU are bit for bit the host's, for any step, seed and stream", async ({ device }) => {
    for (const [step, seed, stream] of [[0, 0, ""], [1, 7, "drop"], [2 ** 32 - 1, 2 ** 32 - 1, "/layer#12:random3"]]) {
        const { graph, ops } = newGraph();
        ops.input("x", [BATCH, 3]);
        const counter = ops.input("step", [], "uint32");
        const fetches = [ops.randomUniform(counter, [BATCH, 1001], seed, stream), ops.randomUniform(counter, [3, 7], seed, `${stream}!`)];
        await compare(device, graph, { fetches }, { "x": [new Array(15).fill(0), [5, 3]], "step": [[step], [], "uint32"] }, { "exact": true });
        check(kernelsOf(device, graph, { fetches }, 5).nodes.some((node) => node.kernel === gpuKernel("randomUniform.philox")), "the numbers are drawn on the GPU");
    }
});

add("composite ops agree with their decompositions on the GPU, and are lowered for dtypes their kernels do not take", async ({ device, plain }) => {
    const random = new Random(15, "composite");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 3);
    const { graph, ops } = newGraph();
    // Channels of 8192 elements each (the chunked sums), and rows of 4 (one invocation each).
    const x = ops.input("x", [BATCH, 32, 32, 4]);
    const scale = ops.input("scale", [4]);
    const offset = ops.input("offset", [32, 4]);
    const g = ops.input("g", [BATCH, 32, 32, 4]);
    const statistics = (axes) => [ops.reduceMean(x, axes, true), ops.variance(x, axes, true)];
    const wide = ops.input("wide", [BATCH, 16, 16, 70]);
    const wideScale = ops.input("wideScale", [70]);
    const wideG = ops.input("wideG", [BATCH, 16, 16, 70]);
    // Groups of 6,400 elements that are not columns, two chunks each, near 1,000: their variance
    // in one pass keeps two passes' accuracy (moments.js).
    const far = ops.add(ops.input("far", [BATCH, 80, 80, 3]), 1000);
    const fetches = [
        ops.softmax(x), ops.logSoftmax(x, 1), ops.sigmoid(x),
        ops.variance(x, [0, 1, 2]), ops.variance(x, [3], true),
        ops.normalize(x, scale, offset, [0, 1, 2]),
        ops.normalize(x, scale, offset, [3], 1e-5),
        ops.normalize(x, offset, scale, [1, 2]),
        // Groups of 128, which one invocation each normalizes in one pass.
        ops.normalize(x, offset, scale, [2, 3]), ops.variance(x, [2, 3]),
        ops.normalizeGrad(x, scale, g, ...statistics([0, 1, 2]), [0, 1, 2]),
        ops.normalizeGrad(x, offset, g, ...statistics([2, 3]), [2, 3], 1e-2),
        // 70 channels of 512 elements: two blocks of columns, the second partly used.
        ops.variance(wide, [0, 1, 2]), ops.normalize(wide, wideScale, wideScale, [0, 1, 2]),
        ops.normalizeGrad(wide, wideScale, wideG, ops.reduceMean(wide, [0, 1, 2], true), ops.variance(wide, [0, 1, 2], true), [0, 1, 2]),
        // A layer normalization's: groups of 70 channels, a workgroup each in one pass; and of
        // 17,920 elements, in chunks.
        ops.normalizeGrad(wide, wideScale, wideG, ops.reduceMean(wide, [3], true), ops.variance(wide, [3], true), [3]),
        ops.normalizeGrad(wide, wideScale, wideG, ops.reduceMean(wide, [1, 2, 3], true), ops.variance(wide, [1, 2, 3], true), [1, 2, 3]),
        ops.variance(far, [1, 2]), ops.normalize(far, ops.constant(2, [], "float32"), ops.constant(1, [], "float32"), [1, 2]),
        // logSumExp: groups of 4,096 and 8,192 (a workgroup each), of 32 and 8 (an invocation each).
        ops.logSumExp(x, [1, 2, 3]), ops.logSumExp(x), ops.logSumExp(x, [2], true), ops.logSumExp(x, [0, 3])
    ];
    const feeds = {
        "x": [numbers(8192), [2, 32, 32, 4]],
        "scale": [numbers(4), [4]],
        "offset": [numbers(128), [32, 4]],
        "g": [numbers(8192), [2, 32, 32, 4]],
        "wide": [numbers(2 * 16 * 16 * 70), [2, 16, 16, 70]],
        "wideScale": [numbers(70), [70]],
        "wideG": [numbers(2 * 16 * 16 * 70), [2, 16, 16, 70]],
        "far": [numbers(2 * 80 * 80 * 3), [2, 80, 80, 3]]
    };
    await compare(device, graph, { fetches }, feeds, { "tolerance": 2e-4 });
    const kernels = new Set(kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel));
    for (const name of [gpuKernel("softmax.rows"), gpuKernel("logSoftmax.rows"), gpuKernel("variance.groups"), gpuKernel("normalize.groups"), gpuKernel("normalizeGrad.groups"), gpuKernel("logSumExp.rows"), gpuKernel("logSumExp.shared")]) {
        check(kernels.has(name), `${name} runs on the GPU`);
    }
    // float16 has no kernels of its own here: the ops are lowered, and still run on the GPU.
    const half = newGraph();
    const h = half.ops.input("h", [BATCH, 8]);
    const narrowFetches = [half.ops.softmax(half.ops.cast(h, "float16")), half.ops.variance(half.ops.cast(h, "float16"), [0])];
    await compare(plain, half.graph, { "fetches": narrowFetches }, { "h": [numbers(16), [2, 8]] }, { "tolerance": stepOf("float16") * 4 });
    const lowered = kernelsOf(plain, half.graph, { "fetches": narrowFetches }).nodes;
    check(!lowered.some((node) => node.op === "softmax" || node.op === "variance"), "the float16 ops are lowered");
    check(lowered.some((node) => node.kernel === gpuKernel("reduceMax.generated")), "their parts run on the GPU");
});

add("many long rows of neighbours, an invocation each, are walked in bands: softmax, logSoftmax, argMax, cumulativeSum and the reductions, as the interpreter", async ({ device }) => {
    // 16,640 rows of 128: a band of 16,384 rows and one of 256. The values repeat, so that rows differ and the feed stays small to make.
    const [rows, length] = [16640, 128];
    const random = new Random(104, "bands");
    const some = Array.from({ "length": 4099 }, () => random.normal() * 3);
    const values = Float32Array.from({ "length": rows * length }, (_, index) => some[index % some.length]);
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, length]);
    const fetches = [ops.softmax(x, 1), ops.logSoftmax(x, 1), ops.argMax(x, 1), ops.cumulativeSum(x, 1), ops.cumulativeSum(x, 1, true, true), ops.reduceSum(x, [1]), ops.reduceMean(x, [1], true), ops.reduceMax(x, [1])];
    const rowsKernels = { "softmax": gpuKernel("softmax.rows"), "logSoftmax": gpuKernel("logSoftmax.rows"), "reduceSum": gpuKernel("reduceSum.generated") };
    const results = await compare(device, graph, { fetches }, { "x": [values, [rows, length]] }, { "tolerance": 2e-4, "kernels": rowsKernels });
    // The last band's rows are written too: the last row's running sum and its sum end where its values' sum does.
    const last = values.subarray((rows - 1) * length).reduce((sum, value) => sum + value, 0);
    check(Math.abs(results[3].at(-1) - last) < 1e-2 && Math.abs(results[5].at(-1) - last) < 1e-2, `the last row's sum: ${results[3].at(-1)} and ${results[5].at(-1)} for ${last}`);
    // Rows across each other (along the first axis) take one dispatch, as before: the same results as the interpreter's.
    const across = newGraph();
    const y = across.ops.input("y", [length, rows]);
    const crossed = [across.ops.argMax(y, 0), across.ops.cumulativeSum(y, 0), across.ops.reduceMax(y, [0])];
    await compare(device, across.graph, { "fetches": crossed }, { "y": [values, [length, rows]] }, { "tolerance": 2e-4 });
});

add("softmax and logSoftmax of long rows, a workgroup per row: as the decomposition, for any length, axis and number of rows", async ({ device }) => {
    const random = new Random(102, "shared softmax");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 3);
    const shared = { "softmax": gpuKernel("softmax.shared"), "logSoftmax": gpuKernel("logSoftmax.shared") };
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    // Rows shorter than a workgroup, as long, not a multiple of it, along an inner axis, of one
    // element, and more rows than a grid dimension allows (65535).
    for (const [shape, axis] of [[[3, 5], 1], [[2, 256], 1], [[3, 700], 1], [[2, 300, 3], 1], [[2, 2, 513], -1], [[4, 1], 1], [[70000, 2], 1]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", shape);
        await compare(device, graph, { "fetches": [ops.softmax(x, axis), ops.logSoftmax(x, axis)] }, { "x": [numbers(count(shape)), shape] }, { "tolerance": 2e-4, "kernels": shared });
    }
    // With the batch dimension, values far apart, infinities, and a row that holds NaN, which is NaN.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 600]);
    const fetches = [ops.softmax(x), ops.logSoftmax(x)];
    const values = numbers(4 * 600).map((value) => value * 30);
    values[5] = -Infinity;
    values[700] = Infinity;
    values[1300] = NaN;
    values[1900] = 1e30;
    const results = await compare(device, graph, { fetches }, { "x": [values, [4, 600]] }, { "tolerance": 2e-4, "kernels": shared });
    check(results[0].slice(1200, 1800).every(Number.isNaN), "a row that holds NaN is NaN");
    check(results[0].slice(0, 600).every(Number.isFinite), "a row beside it is not");
    // Kernel selection takes it for long rows whose values are neighbours, or few; not for short rows, nor for many rows far apart.
    for (const [shape, axis, long] of [[[BATCH, 600], 1, true], [[BATCH, 255], 1, false], [[BATCH, 600, 4], 1, true], [[BATCH, 600, 64], 1, true], [[BATCH, 600, 2048], 1, false]]) {
        const chosen = newGraph();
        const input = chosen.ops.input("x", shape);
        const kernels = kernelsOf(device, chosen.graph, { "fetches": [chosen.ops.softmax(input, axis), chosen.ops.logSoftmax(input, axis)] }).nodes.map((node) => node.kernel);
        for (const op of ["softmax", "logSoftmax"]) {
            check(kernels.includes(`${gpuBackend.name}.${op}.${long ? "shared" : "rows"}`), `${shape.slice(1)}: ${kernels.join(", ")}`);
        }
    }
});

add("reductions of few long sums are split into chunks, with the same results", async ({ device }) => {
    const random = new Random(16, "split");
    const { graph, ops } = newGraph();
    // Values computed on the GPU, as in a model: reductions of fed inputs, which the host has
    // already, with small results, would run on the host.
    const x = ops.mul(ops.input("x", [BATCH, 64, 32, 3]), 2);
    const ints = ops.mul(ops.input("ints", [BATCH, 64, 32, 3], "int32"), 3);
    const bytes = ops.add(ops.input("bytes", [BATCH, 64, 32, 3], "uint8"), 1);
    // 300 channels of 1,056 elements, columns that are many: split all the same, five blocks of
    // columns, the last partly used.
    const wide = ops.mul(ops.input("wide", [BATCH, 16, 22, 300]), 2);
    const fetches = [
        ops.reduceSum(x, [0, 1, 2]), ops.reduceMean(x, [0, 1, 2], true), ops.reduceMax(x, [0, 1, 2]), ops.reduceSum(x),
        ops.reduceSum(ints, [0, 1, 2]), ops.reduceMax(ints, [0, 1, 2]), ops.reduceSum(bytes, [0, 1, 2]), ops.reduceMax(bytes),
        ops.reduceSum(wide, [0, 1, 2]), ops.reduceMax(wide, [0, 1, 2])
    ];
    const count = 3 * 64 * 32 * 3;
    const values = Array.from({ "length": count }, () => random.normal());
    // One NaN in the second channel: the largest there is NaN, as Math.max finds it.
    values[1] = NaN;
    const intValues = Array.from({ "length": count }, () => random.below(2 ** 31) * (random.below(2) === 0 ? 1 : -1));
    await compare(device, graph, { fetches }, {
        "x": [values, [3, 64, 32, 3]],
        "ints": [intValues, [3, 64, 32, 3], "int32"],
        "bytes": [intValues.map((value) => Math.abs(value) % 256), [3, 64, 32, 3], "uint8"],
        "wide": [Array.from({ "length": 3 * 16 * 22 * 300 }, () => random.normal()), [3, 16, 22, 300]]
    }, { "tolerance": 1e-4 });
    const kernels = kernelsOf(device, graph, { fetches }, 3).nodes.map((node) => node.kernel);
    // On "vulkan" and "cuda" a reduction of a sum or mean that reads through the work before it
    // is split all the same: the split kernel with that work as its prologue (".ofFused").
    check(kernels.filter((name) => /\.(split|ofFused)$/.test(name)).length === fetches.length, `every reduction is split: ${kernels.join(", ")}`);
});

add("a split reduction of nothing gives what the other kernels give: 0, NaN and the smallest value", async ({ device }) => {
    const { graph, ops } = newGraph();
    // Computed on the GPU, as in a model; the reduced axis has no elements.
    const x = ops.mul(ops.input("x", [BATCH, 0, 3]), 2);
    const fetches = [ops.reduceSum(x, [1]), ops.reduceMean(x, [1]), ops.reduceMax(x, [1])];
    const kernels = { "reduceSum": gpuKernel("reduceSum.split"), "reduceMean": gpuKernel("reduceMean.split"), "reduceMax": gpuKernel("reduceMax.split") };
    const results = await compare(device, graph, { fetches }, { "x": [[], [2, 0, 3]] }, { "exact": true, kernels });
    same(results, [new Array(6).fill(0), new Array(6).fill(NaN), new Array(6).fill(-Infinity)], "the results");
    const executable = new Executable(graph, { fetches }, { "backend": gpuBackend.name, device, kernels });
    try {
        const chosen = executable.plan(2).nodes.map((node) => node.kernel).filter((name) => name.endsWith(".split"));
        same(chosen.sort(), Object.values(kernels).sort(), "the kernels");
    } finally {
        executable.dispose();
    }
});

add("forcing a kernel that does not exist names the kernels of the GPU and of its host", async ({ device }) => {
    const { graph, ops } = newGraph();
    const product = ops.matmul(ops.input("a", [BATCH, 3]), ops.input("b", [3, 2]));
    throws(() => new Executable(graph, { "fetches": [product] }, { "backend": gpuBackend.name, device, "kernels": { "matmul": "nope" } }),
        (error) => error instanceof gw.errors.CompileError
            && error.message.includes(`Kernel "nope" cannot run op "matmul" on backend "${gpuBackend.name}", nor on the host ("js"). Kernels that can: `)
            && error.message.includes(gpuKernel("matmul.tiled")) && error.message.includes("js.matmul.reference"),
        "the message");
});

add("a layer's ops run as one kernel on the GPU (rewrite rules), as the ops they replace", async ({ device }) => {
    const random = new Random(18, "layers");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    // A Conv2D layer's op runs with the kernel that kernel selection prefers, and with the other.
    for (const [conv, forced] of [[false, null], [true, null], [true, gpuKernel("conv2dBias.direct")], [true, gpuKernel("conv2dBias.split")]]) {
        for (const relu of [false, true]) {
            const kernels = forced ? { "conv2dBias": forced } : {};
            const { graph, ops } = newGraph();
            // Computed on the GPU, as in a model.
            const x = ops.mul(ops.input("x", conv ? [BATCH, 6, 6, 3] : [BATCH, 20]), 1.5);
            const kernel = ops.input("kernel", conv ? [3, 3, 3, 5] : [20, 5]);
            const bias = ops.input("bias", [5]);
            const sum = ops.add(conv ? ops.conv2d(x, kernel, [2, 2], "same") : ops.matmul(x, kernel), bias);
            const fetches = [relu ? ops.relu(sum) : sum];
            await compare(device, graph, { fetches }, {
                "x": conv ? [numbers(216), [2, 6, 6, 3]] : [numbers(40), [2, 20]],
                "kernel": conv ? [numbers(135), [3, 3, 3, 5]] : [numbers(100), [20, 5]],
                "bias": [numbers(5), [5]]
            }, { "tolerance": 1e-5, kernels });
            const chosen = kernelsOf(device, graph, { fetches }, 2, kernels).nodes.map((node) => node.kernel);
            // A product of 2 rows runs on the kernel of few rows.
            const fused = forced ?? (conv ? gpuKernel("conv2dBias.tiled") : gpuKernel("dense.rows"));
            check(chosen.includes(fused) && !chosen.some((name) => name.startsWith(gpuKernel("add"))), `${fused}: ${chosen.join(", ")}`);
        }
    }
});

add("quantization: codes, values and products of codes on the GPU, as on the host", async ({ device, plain }) => {
    const random = new Random(19, "quantize");
    const count = 2 * 64;
    // Ties of every scale below (multiples of 1/16), their neighbours, values that saturate, NaN,
    // infinities and random numbers.
    const values = [0, -0, NaN, Infinity, -Infinity, 1e6, -1e6, 0.0625, -0.0625, 0.1875, 2.5, -3.5, 1.25];
    while (values.length < count) {
        const tie = (random.below(400) - 200 + 0.5) / 8;
        values.push(tie, Math.fround(tie * (1 + 2 ** -22)), random.normal() * 20);
    }
    values.length = count;
    // With powers of two as scales, the GPU divides exactly, so its codes are the host's.
    const powers = Array.from({ "length": 64 }, (_, index) => 2 ** ((index % 7) - 3));
    for (const [target, label] of [[device, "device"], [plain, "32-bit"]]) {
        const { graph, ops } = newGraph();
        // Computed on the GPU, as in a model.
        const x = ops.mul(ops.input("x", [BATCH, 64]), 1);
        const x16 = ops.cast(x, "float16");
        const channels = ops.reshape(x, [BATCH, 16, 4]);
        const fetches = [
            ops.quantize(x, ops.constant(0.25, []), "int8"),
            ops.quantize(x, ops.constant(powers, [64]), "int8"),
            ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "int4"),
            ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "uint8"),
            ops.quantize(x, ops.constant(0.5, [], "float16"), "int16"),
            // float16 operands: the quotient is rounded to float16 first, as on the host.
            ops.quantize(x16, ops.constant(0.25, [], "float16"), "int8"),
            ops.quantize(x16, ops.constant(0.25, []), "int32"),
            ops.dequantize(ops.quantize(x, ops.constant(0.25, []), "int8"), ops.constant(-0.375, [])),
            ops.dequantize(ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "int4"), ops.constant([1, 0.5, 2, 3], [4]))
        ];
        const feeds = { "x": [values, [2, 64]] };
        await compare(target, graph, { fetches }, feeds, { "exact": true });
        await compare(target, graph, { fetches }, feeds, { "exact": true, "fusion": false });
        const kernels = kernelsOf(target, graph, { fetches }).nodes;
        check(!kernels.some((node) => node.op.includes("quantize") && !node.kernel.startsWith(gpuKernel(""))), `${label}: quantize runs on the GPU`);
    }

    // Any other scale: WGSL divides to within 2.5 units in the last place, so a quotient next to a
    // halfway point may round to the next code.
    {
        const { graph, ops } = newGraph();
        const scales = Array.from({ "length": 64 }, () => 0.01 + random.below(1000) / 997);
        const codes = ops.quantize(ops.mul(ops.input("x", [BATCH, 64]), 1), ops.constant(scales, [64]), "int8");
        const feeds = { "x": new Tensor(values, [2, 64]) };
        const executable = new Executable(graph, { "fetches": [codes] }, { "backend": gpuBackend.name, device });
        try {
            const [expected] = run(graph, { feeds, "fetches": [codes] });
            const [actual] = await executable.run({ feeds });
            let different = 0;
            expected[VALUES].forEach((code, index) => {
                check(Math.abs(actual[VALUES][index] - code) <= 1, `code ${index}: ${actual[VALUES][index]} is not within 1 of ${code}`);
                different += actual[VALUES][index] === code ? 0 : 1;
            });
            check(different <= count / 16, `${different} codes differ`);
            [expected, actual].forEach((tensor) => tensor.dispose());
        } finally {
            executable.dispose();
            feeds.x.dispose();
        }
    }

    // Products of codes: summed in int32, exactly (and wrapping as int32 does), then rescaled.
    {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [BATCH, 37], "int8");
        const b = ops.input("b", [37, 19], "int4");
        const wideA = ops.input("wideA", [BATCH, 37], "int32");
        const wideB = ops.input("wideB", [37, 19], "int32");
        const rows = ops.input("rows", [BATCH, 1]);
        const columns = ops.input("columns", [19]);
        const fetches = [
            ops.quantizedMatmul(a, rows, b, columns),
            ops.quantizedMatmul(a, ops.constant(0.5, []), b, ops.constant(-0.125, [])),
            ops.quantizedMatmul(wideA, ops.constant(1, []), wideB, columns)
        ];
        const codes = (length, bits) => Array.from({ "length": length }, () => random.below(2 ** bits) - 2 ** (bits - 1));
        await compare(device, graph, { fetches }, {
            "a": [codes(2 * 37, 8), [2, 37], "int8"],
            "b": [codes(37 * 19, 4), [37, 19], "int4"],
            "wideA": [codes(2 * 37, 32), [2, 37], "int32"],
            "wideB": [codes(37 * 19, 32), [37, 19], "int32"],
            "rows": [[0.01, 3.5], [2, 1]],
            "columns": [Array.from({ "length": 19 }, () => random.normal()), [19]]
        }, { "exact": true });
        const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
        // Products of 2 rows: on the kernel of few rows.
        check(kernels.filter((name) => name === gpuKernel("quantizedMatmul.rows")).length === fetches.length, `quantizedMatmul runs on the GPU: ${kernels.join(", ")}`);
    }
});

// A product of at most 4 rows a product ran on the tiled kernel, whose blocks of 4 x 4 spent most
// of their rows on nothing: a 3072 x 512 product of one row took 0.13 ms. Such products now run on
// a kernel of their own (shaders/rows-product.js), which kernel selection takes for them.
add("products of few rows in a pass of their own: matmul, dense, quantizedMatmul and transposes, as the interpreter", async ({ device }) => {
    const random = new Random(36, "rows");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const integers = (count, bits) => Array.from({ "length": count }, () => random.below(2 ** bits) - 2 ** (bits - 1));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    const rows = { "matmul": gpuKernel("matmul.rows"), "dense": gpuKernel("dense.rows"), "quantizedMatmul": gpuKernel("quantizedMatmul.rows"), "matmulTransposed": gpuKernel("matmulTransposed.rows") };
    // One element; a long sum of one row; 4 rows; columns not a multiple of a workgroup's; a batch
    // of products of 2 rows; no columns; an empty sum.
    for (const [aShape, bShape] of [[[1, 1], [1, 1]], [[1, 3072], [3072, 512]], [[4, 5], [5, 2]], [[3, 1000], [1000, 700]], [[3, 2, 200], [3, 200, 40]], [[2, 30], [30, 0]], [[4, 0], [0, 3]]]) {
        const { graph, ops } = newGraph();
        await compare(device, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
            "a": [numbers(count(aShape)), aShape],
            "b": [numbers(count(bShape)), bShape]
        }, { "tolerance": 1e-4, "kernels": rows });
    }
    // int32 products, which wrap exactly in any order; float16, summed in float32 and rounded once;
    // a Dense layer; products of codes; a product of a transpose, read as it is.
    {
        const { graph, ops } = newGraph();
        const x = ops.mul(ops.input("x", [BATCH, 300]), 1.5);
        const fetches = [
            ops.matmul(ops.input("ints", [BATCH, 300], "int32"), ops.input("intKernel", [300, 3], "int32")),
            ops.matmul(ops.cast(x, "float16"), ops.cast(ops.input("half", [300, 6]), "float16")),
            ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [300, 40])), ops.input("bias", [40]))),
            ops.quantizedMatmul(ops.input("codes", [BATCH, 300], "int8"), ops.input("scales", [BATCH, 1]), ops.input("kernelCodes", [300, 19], "int4"), ops.input("columns", [19])),
            ops.matmul(x, ops.transpose(ops.input("wide", [70, 300])))
        ];
        const feeds = {
            "x": [numbers(3 * 300), [3, 300]],
            "ints": [integers(3 * 300, 32), [3, 300], "int32"],
            "intKernel": [integers(300 * 3, 32), [300, 3], "int32"],
            "half": [numbers(300 * 6), [300, 6]],
            "kernel": [numbers(300 * 40), [300, 40]],
            "bias": [numbers(40), [40]],
            "codes": [integers(3 * 300, 8), [3, 300], "int8"],
            "scales": [numbers(3), [3, 1]],
            "kernelCodes": [integers(300 * 19, 4), [300, 19], "int4"],
            "columns": [numbers(19), [19]],
            "wide": [numbers(70 * 300), [70, 300]]
        };
        await compare(device, graph, { fetches }, feeds, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4) });
        const chosen = kernelsOf(device, graph, { fetches }, 3).nodes.map((node) => node.kernel);
        for (const name of [rows.matmul, rows.dense, rows.quantizedMatmul, rows.matmulTransposed]) {
            check(chosen.includes(name), `${name} among ${chosen.join(", ")}`);
        }
    }
    // Kernel selection takes it for 4 rows, not for 5.
    for (const [height, rowsKernel] of [[4, true], [5, false]]) {
        const { graph, ops } = newGraph();
        const result = ops.matmul(ops.input("a", [height, 64]), ops.input("b", [64, 64]));
        const kernels = kernelsOf(device, graph, { "fetches": [result] }).nodes.map((node) => node.kernel);
        check(kernels.includes(rows.matmul) === rowsKernel, `${height} rows: ${kernels.join(", ")}`);
    }
});
