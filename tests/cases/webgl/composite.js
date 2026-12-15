// WebGL cases: the kernels of composite ops (softmax, logSoftmax, variance, normalize,
// normalizeGrad, reduceMaxGrad: shaders/softmax.js, normalize.js and max-grad.js) and of a layer
// as one op (dense, conv2dBias), split kernel gradients and reductions, against the interpreter,
// on every configuration; and the ops lowered to their decompositions where the kernels do not
// take the dtype (float16). Packed and blocked kernels are in packed.js, attention's in attention.js.

import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { caseList, check, compare, kernelsOf, newGraph, same, stepOf } from "../webgpu/checks.js";

export const { cases, add } = caseList();

add("composite ops agree with their decompositions, and are lowered for dtypes their kernels do not take", async ({ device, backend }) => {
    const random = new Random(15, "webgl composite");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 3);
    const { graph, ops } = newGraph();
    // Channels of 72 elements each, and rows of 4. (Larger shapes test nothing more here: a
    // pixel loops over its group, and Direct3D's compiler takes long over long loops.)
    const x = ops.input("x", [BATCH, 6, 6, 4]);
    const scale = ops.input("scale", [4]);
    const offset = ops.input("offset", [6, 4]);
    const g = ops.input("g", [BATCH, 6, 6, 4]);
    const statistics = (axes) => [ops.reduceMean(x, axes, true), ops.variance(x, axes, true)];
    const fetches = [
        ops.softmax(x), ops.logSoftmax(x, 1),
        ops.variance(x, [0, 1, 2]), ops.variance(x, [3], true),
        ops.normalize(x, scale, offset, [0, 1, 2]),
        ops.normalize(x, scale, offset, [3], 1e-5),
        ops.normalize(x, offset, scale, [1, 2]),
        ops.normalizeGrad(x, scale, g, ...statistics([0, 1, 2]), [0, 1, 2]),
        ops.normalizeGrad(x, offset, g, ...statistics([2, 3]), [2, 3], 1e-2)
    ];
    const feeds = {
        "x": [numbers(288), [2, 6, 6, 4]],
        "scale": [numbers(4), [4]],
        "offset": [numbers(24), [6, 4]],
        "g": [numbers(288), [2, 6, 6, 4]]
    };
    await compare(device, graph, { fetches }, feeds, { "tolerance": 2e-4, backend });
    const kernels = new Set(kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.map((node) => node.kernel));
    for (const kind of ["softmax.rows", "logSoftmax.rows", "variance.groups", "normalize.groups", "normalizeGrad.groups"]) {
        check(kernels.has(`${backend}.${kind}`), `${backend}.${kind} runs on the device: ${[...kernels].join(", ")}`);
    }
    // float16 has no kernels of its own here: the ops are lowered, and still run on the device.
    const half = newGraph();
    const h = half.ops.input("h", [BATCH, 8]);
    const narrow = [half.ops.softmax(half.ops.cast(h, "float16")), half.ops.variance(half.ops.cast(h, "float16"), [0])];
    await compare(device, half.graph, { "fetches": narrow }, { "h": [numbers(16), [2, 8]] }, { "tolerance": stepOf("float16") * 4, backend });
    const lowered = kernelsOf(device, half.graph, { "fetches": narrow }, 2, {}, backend).nodes;
    check(!lowered.some((node) => node.op === "softmax" || node.op === "variance"), "the float16 ops are lowered");
    check(lowered.some((node) => node.kernel === `${backend}.reduceMax.direct`), "their parts run on the device");
});

add("reduceMaxGrad: ties share, NaN and signed zeros count, small and large groups", async ({ device, backend }) => {
    const random = new Random(37, "webgl max gradient");
    const { graph, ops } = newGraph();
    const x = ops.mul(ops.input("x", [BATCH, 8, 6]), 1);
    const long = ops.mul(ops.input("long", [BATCH, 100]), 1);
    const groups = [[ops.reshape(x, [BATCH, 4, 2, 3, 2]), [2, 4], false], [x, [2], true], [x, [1, 2], false], [long, [1], false]];
    const feeds = {};
    const fetches = groups.map(([value, axes, keepDims], index) => {
        const y = ops.reduceMax(value, axes, keepDims);
        const shape = y.shape.map((size) => (size === BATCH ? 2 : size));
        feeds[`g${index}`] = [Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => random.normal()), shape];
        return ops.reduceMaxGrad(value, y, ops.input(`g${index}`, y.shape), axes, keepDims);
    });
    // Values from a few, so that many tie, with both zeros among them, and NaN where GLSL sees
    // bits.
    const few = [0, -0, 1, 2, 2, backend === "webgl2" ? NaN : 2, -1, 3];
    feeds.x = [Array.from({ "length": 96 }, () => few[random.below(few.length)]), [2, 8, 6]];
    feeds.long = [Array.from({ "length": 200 }, () => (random.below(20) === 0 ? 9 : random.normal())), [2, 100]];
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-6, backend });
    const kernels = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => node.op === "reduceMaxGrad").map((node) => node.kernel);
    same(kernels, new Array(4).fill(`${backend}.reduceMaxGrad.groups`), "the kernels");
});

add("a layer's ops run as one kernel (rewrite rules), as the ops they replace", async ({ device, backend }) => {
    const random = new Random(18, "webgl layers");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    for (const conv of [false, true]) {
        for (const relu of [false, true]) {
            const { graph, ops } = newGraph();
            // Computed on the device, as in a model.
            const x = ops.mul(ops.input("x", conv ? [BATCH, 6, 6, 3] : [BATCH, 20]), 1.5);
            const kernel = ops.input("kernel", conv ? [3, 3, 3, 5] : [20, 5]);
            const bias = ops.input("bias", [5]);
            const sum = ops.add(conv ? ops.conv2d(x, kernel, [2, 2], "same") : ops.matmul(x, kernel), bias);
            const fetches = [relu ? ops.relu(sum) : sum];
            await compare(device, graph, { fetches }, {
                "x": conv ? [numbers(216), [2, 6, 6, 3]] : [numbers(40), [2, 20]],
                "kernel": conv ? [numbers(135), [3, 3, 3, 5]] : [numbers(100), [20, 5]],
                "bias": [numbers(5), [5]]
            }, { "tolerance": 1e-5, backend });
            const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.map((node) => node.kernel);
            // dense packs its sum of 20 values, but on bytes, which hold one value a texel.
            const fused = `${backend}.${conv ? "conv2dBias.direct" : (device.target.texels === "bytes" ? "dense.direct" : "dense.packed")}`;
            check(chosen.includes(fused) && !chosen.some((name) => name.startsWith(`${backend}.add`)), `${fused}: ${chosen.join(", ")}`);
        }
    }
});

add("a kernel gradient of few elements over many positions is split into chunks, as the direct kernel", async ({ device, backend }) => {
    const random = new Random(21, "webgl kernel gradient");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64, 32, 2]);
    const g = ops.input("g", [BATCH, 32, 32, 3]);
    const fetches = [ops.conv2dKernelGradient(x, g, [3, 3], [2, 1], "same")];
    // 4 * 32 * 32 positions, in four chunks, and 3 * 3 * 2 * 3 kernel elements.
    const feeds = { "x": [numbers(16384), [4, 64, 32, 2]], "g": [numbers(12288), [4, 32, 32, 3]] };
    for (const kernel of ["split", "direct"]) {
        const kernels = { "conv2dKernelGradient": `${backend}.conv2dKernelGradient.${kernel}` };
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 4, {}, backend).nodes.map((node) => node.kernel);
    check(chosen.includes(`${backend}.conv2dKernelGradient.split`), `the split kernel: ${chosen.join(", ")}`);
});

add("reductions of few long sums are split into chunks, as the direct kernel", async ({ device, backend }) => {
    const random = new Random(23, "webgl split reductions");
    const { graph, ops } = newGraph();
    // 2 * 64 * 33 elements of each of 3 channels, in 65 chunks of 65 (the last of 64); and all of
    // them, in 113 chunks of 113 (the last of 16).
    // Computed on the device, as in a model (small results of values on the host stay there).
    const x = ops.mul(ops.input("x", [BATCH, 64, 33, 3]), 1.5);
    const fetches = [ops.reduceSum(x, [0, 1, 2]), ops.reduceMean(x, [0, 1, 2], true), ops.reduceMax(x, [0, 1, 2]), ops.reduceSum(x)];
    const feeds = { "x": [Array.from({ "length": 12672 }, () => random.normal()), [2, 64, 33, 3]] };
    for (const kernel of ["split", "direct"]) {
        const kernels = Object.fromEntries(["reduceSum", "reduceMean", "reduceMax"].map((op) => [op, `${backend}.${op}.${kernel}`]));
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.map((node) => node.kernel);
    check(["reduceSum", "reduceMean", "reduceMax"].every((op) => chosen.includes(`${backend}.${op}.split`)), `the split kernels: ${chosen.join(", ")}`);
});

// A pixel per group left most of the GPU idle for a BatchNormalization's few long groups (its
// channels): ResNet-50's statistics took 70% of a training step. They are split into chunks too.
add("variance, normalize and normalizeGrad of few long groups are split into chunks, as the group kernels", async ({ device, backend }) => {
    const random = new Random(41, "webgl split normalization");
    const { graph, ops } = newGraph();
    // 2 * 64 * 33 elements of each of 3 channels, in 65 chunks of 65 (the last of 64), offset so
    // that the mean is far from 0; and a group of every element.
    const input = ops.input("x", [BATCH, 64, 33, 3]);
    const x = ops.add(ops.mul(input, 1.5), 20);
    const scale = ops.input("scale", [3]);
    const offset = ops.input("offset", [3]);
    const g = ops.mul(input, -0.5);
    const statistics = (axes) => [ops.reduceMean(x, axes, true), ops.variance(x, axes, true)];
    const fetches = [
        ops.variance(x, [0, 1, 2]), ops.variance(x, [0, 1, 2, 3], true),
        ops.normalize(x, scale, offset, [0, 1, 2], 1e-3),
        ops.normalizeGrad(x, scale, g, ...statistics([0, 1, 2]), [0, 1, 2], 1e-3)
    ];
    const feeds = {
        "x": [Array.from({ "length": 12672 }, () => random.normal()), [2, 64, 33, 3]],
        "scale": [[1.5, -0.5, 2], [3]],
        "offset": [[0.25, 1, -3], [3]]
    };
    const ops3 = ["variance", "normalize", "normalizeGrad"];
    for (const kernel of ["split", "groups"]) {
        const kernels = Object.fromEntries(ops3.map((op) => [op, `${backend}.${op}.${kernel}`]));
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.map((node) => node.kernel);
    check(ops3.every((op) => chosen.includes(`${backend}.${op}.split`)), `the split kernels: ${chosen.join(", ")}`);
});
