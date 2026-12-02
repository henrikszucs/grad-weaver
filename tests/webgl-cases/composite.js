// WebGL cases: the kernels of composite ops (softmax, logSoftmax, variance, normalize,
// normalizeGrad, reduceMaxGrad: shaders/groups.js and normalize.js) and of a layer as one op
// (dense, conv2dBias), split kernel gradients and reductions, packed convolutions and kernel
// gradients, against the interpreter, on every configuration; and the ops lowered to their
// decompositions where the kernels do not take the dtype (float16) or there is none (attention).

import { registerKernel } from "../../src/backend/kernels.js";
import { passesKernel } from "../../src/backend/webgl/kernels/helpers.js";
import { conv2dKernelGradientPackedPasses } from "../../src/backend/webgl/shaders/kernel-gradient-packed.js";
import { matmulPackedPasses } from "../../src/backend/webgl/shaders/products-packed.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Random } from "../../src/core/random.js";
import { caseList, check, compare, kernelsOf, newGraph, same, stepOf } from "../webgpu-cases/checks.js";

export const { cases, add } = caseList();

// The packed kernel gradient and products aiming at 1,000 pixels, for chunks at small shapes (the
// products' of 2 texels or fewer); never chosen unless forced.
for (const backend of ["webgl2", "webgl"]) {
    registerKernel({
        "name": `${backend}.conv2dKernelGradient.packed-test`,
        ...passesKernel(backend, "conv2dKernelGradient", (node, target) => conv2dKernelGradientPackedPasses(node, target, 1000), { "dtypes": ["float32"], "cost": () => 100 })
    });
    for (const op of ["matmul", "dense"]) {
        registerKernel({
            "name": `${backend}.${op}.packed-test`,
            ...passesKernel(backend, op, (node, target) => matmulPackedPasses(node, target, { "pixels": 1000, "least": 2 }), { "dtypes": ["float32"], "cost": () => 100 })
        });
    }
}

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

add("kernel gradients with four values per texel, as the direct kernel, in chunks of one row and of several", async ({ device, backend }) => {
    const random = new Random(31, "webgl packed kernel gradients");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // 13 channels in, 9 out (a part of a texel); 2 * 5 rows of the gradient with strides [2, 1],
    // in chunks of 3 rows and a last one of 1 where 1,000 pixels are aimed at.
    const x = ops.mul(ops.input("x", [BATCH, 9, 11, 13]), 1.5);
    const g = ops.input("g", [BATCH, 5, 11, 9]);
    const h = ops.input("h", [BATCH, 4, 5, 9]);
    const fetches = [ops.conv2dKernelGradient(x, g, [3, 3], [2, 1], "same"), ops.conv2dKernelGradient(x, h, [2, 3], [2, 2], "valid")];
    const feeds = { "x": [numbers(2574), [2, 9, 11, 13]], "g": [numbers(990), [2, 5, 11, 9]], "h": [numbers(360), [2, 4, 5, 9]] };
    // Bytes hold one value a texel: there the packed kernel does not run.
    const packed = device.target.texels !== "bytes";
    for (const kind of packed ? ["packed", "packed-test", "direct"] : ["direct"]) {
        const kernels = { "conv2dKernelGradient": `${backend}.conv2dKernelGradient.${kind}` };
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => node.op === "conv2dKernelGradient").map((node) => node.kernel);
    check(chosen.length === 2 && chosen.every((name) => !packed || name === `${backend}.conv2dKernelGradient.packed`), `the kernels: ${chosen.join(", ")}`);
});

add("products with four values per texel, as the direct kernels: matmul, batched and not, and dense, whole and in chunks", async ({ device, backend }) => {
    const random = new Random(37, "webgl packed products");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // Inner dimensions of 13 (a part of a texel) and 40, whole; a weight's gradient of 6 x 13
    // results, each a sum over the batch's 2 x 37 rows, in two chunks of 10 and 9 texels; and
    // every product in chunks of 2 texels or fewer where 1,000 pixels are aimed at. Each input is
    // computed on the device first, as in a model.
    const input = (name, shape) => ops.mul(ops.input(name, shape), 1.5);
    const x = input("x", [BATCH, 37, 13]);
    const w = input("w", [13, 5]);
    const v = input("v", [13, 5]);
    const bias = input("bias", [5]);
    const q = input("q", [BATCH, 3, 7, 40]);
    const k = input("k", [BATCH, 3, 40, 6]);
    const g = input("g", [BATCH, 37, 6]);
    const fetches = [
        ops.matmul(x, w),
        ops.relu(ops.add(ops.matmul(x, v), bias)),
        ops.matmul(q, k),
        ops.matmul(ops.transpose(ops.reshape(g, [-1, 6]), [1, 0]), ops.reshape(x, [-1, 13]))
    ];
    const feeds = {
        "x": [numbers(962), [2, 37, 13]], "w": [numbers(65), [13, 5]], "v": [numbers(65), [13, 5]], "bias": [numbers(5), [5]],
        "q": [numbers(1680), [2, 3, 7, 40]], "k": [numbers(1440), [2, 3, 40, 6]], "g": [numbers(444), [2, 37, 6]]
    };
    // Bytes hold one value a texel: there the direct kernels run.
    const packed = device.target.texels !== "bytes";
    for (const kind of packed ? ["packed", "packed-test", "direct"] : ["direct"]) {
        const kernels = Object.fromEntries(["matmul", "dense"].map((op) => [op, `${backend}.${op}.${kind}`]));
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => node.op === "matmul" || node.op === "dense").map((node) => node.kernel);
    check(chosen.length === 4 && chosen.every((name) => name.endsWith(packed ? ".packed" : ".direct")), `the kernels: ${chosen.join(", ")}`);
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

add("convolutions with four values per texel, as the direct kernels: conv2d, conv2dBias, conv2dTranspose", async ({ device, backend }) => {
    const random = new Random(29, "webgl packed convolutions");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // 13 channels in, 9 out: rows that end in a part of a texel, both ways.
    const x = ops.mul(ops.input("x", [BATCH, 9, 11, 13]), 1.5);
    const kernel = ops.input("kernel", [3, 3, 13, 9]);
    const g = ops.input("g", [BATCH, 5, 6, 9]);
    const bias = ops.input("bias", [9]);
    const fetches = [
        ops.conv2d(x, kernel, [2, 2], "same"),
        ops.relu(ops.add(ops.conv2d(x, kernel, [1, 1], "valid"), bias)),
        ops.conv2dTranspose(g, kernel, [9, 11], [2, 2], "same")
    ];
    const feeds = { "x": [numbers(2574), [2, 9, 11, 13]], "kernel": [numbers(1053), [3, 3, 13, 9]], "g": [numbers(540), [2, 5, 6, 9]], "bias": [numbers(9), [9]] };
    // Bytes hold one value a texel: there the direct kernels run.
    const packed = device.target.texels !== "bytes";
    for (const kind of packed ? ["packed", "direct"] : ["direct"]) {
        const kernels = Object.fromEntries(["conv2d", "conv2dBias", "conv2dTranspose"].map((op) => [op, `${backend}.${op}.${kind}`]));
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => /conv/.test(node.op)).map((node) => node.kernel);
    check(chosen.length === 3 && chosen.every((name) => name.endsWith(packed ? ".packed" : ".direct")), `the kernels: ${chosen.join(", ")}`);
});
