// WebGL cases: the kernels with four values per texel (packed) and with blocks of results a pixel
// (blocked): convolutions, kernel gradients and products, against the interpreter and the direct
// kernels, on every configuration, with the shapes that end in parts of texels and of blocks, and
// chunks of several rows; which of them kernel selection takes; and that a device that draws one
// output at a time has no blocks.

import { registerKernel } from "../../../src/backend/kernels.js";
import { passesKernel } from "../../../src/backend/webgl/kernels/helpers.js";
import { conv2dKernelGradientBlockedPasses } from "../../../src/backend/webgl/shaders/kernel-gradient-blocked.js";
import { conv2dKernelGradientPackedPasses } from "../../../src/backend/webgl/shaders/kernel-gradient-packed.js";
import { matmulBlockedPasses } from "../../../src/backend/webgl/shaders/products-blocked.js";
import { matmulPackedPasses } from "../../../src/backend/webgl/shaders/products-packed.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { caseList, check, compare, kernelsOf, newGraph } from "../webgpu/checks.js";

export const { cases, add } = caseList();

// The packed kernel gradient and products and the blocked products aiming at 1,000 pixels, and the
// blocked kernel gradient at 300, for chunks at small shapes (the products' of 2 texels or fewer);
// never chosen unless forced.
const fourOutputs = (node, device) => device.target.maxDrawBuffers >= 4;
for (const backend of ["webgl2", "webgl"]) {
    registerKernel({
        "name": `${backend}.conv2dKernelGradient.packed-test`,
        ...passesKernel(backend, "conv2dKernelGradient", (node, target) => conv2dKernelGradientPackedPasses(node, target, 1000), { "dtypes": ["float32"], "cost": () => 100 })
    });
    registerKernel({
        "name": `${backend}.conv2dKernelGradient.blocked-test`,
        ...passesKernel(backend, "conv2dKernelGradient", (node, target) => conv2dKernelGradientBlockedPasses(node, target, 300), { "dtypes": ["float32"], "cost": () => 100, "supports": fourOutputs })
    });
    for (const op of ["matmul", "dense", "matmulTransposed"]) {
        registerKernel({
            "name": `${backend}.${op}.packed-test`,
            ...passesKernel(backend, op, (node, target) => matmulPackedPasses(node, target, { "pixels": 1000, "least": 2 }), { "dtypes": ["float32"], "cost": () => 100 })
        });
        registerKernel({
            "name": `${backend}.${op}.blocked-test`,
            ...passesKernel(backend, op, (node, target) => matmulBlockedPasses(node, target, { "pixels": 1000, "least": 2 }), { "dtypes": ["float32"], "cost": () => 100, "supports": fourOutputs })
        });
    }
}

add("kernel gradients with four values per texel and in blocks, as the direct kernel, in chunks of one row and of several", async ({ device, backend }) => {
    const random = new Random(31, "webgl packed kernel gradients");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // 13 channels in, 9 out (a part of a texel); 2 * 5 rows of the gradient with strides [2, 1],
    // in chunks of 3 rows and a last one of 1 where 1,000 pixels are aimed at (300 in blocks).
    const x = ops.mul(ops.input("x", [BATCH, 9, 11, 13]), 1.5);
    const g = ops.input("g", [BATCH, 5, 11, 9]);
    const h = ops.input("h", [BATCH, 4, 5, 9]);
    const fetches = [ops.conv2dKernelGradient(x, g, [3, 3], [2, 1], "same"), ops.conv2dKernelGradient(x, h, [2, 3], [2, 2], "valid")];
    const feeds = { "x": [numbers(2574), [2, 9, 11, 13]], "g": [numbers(990), [2, 5, 11, 9]], "h": [numbers(360), [2, 4, 5, 9]] };
    // Bytes hold one value a texel: there neither runs. Blocks need four draw buffers.
    const packed = device.target.texels !== "bytes";
    const blocked = packed && device.target.maxDrawBuffers >= 4;
    for (const kind of [...(blocked ? ["blocked", "blocked-test"] : []), ...(packed ? ["packed", "packed-test"] : []), "direct"]) {
        const kernels = { "conv2dKernelGradient": `${backend}.conv2dKernelGradient.${kind}` };
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => node.op === "conv2dKernelGradient").map((node) => node.kernel);
    const expected = `${backend}.conv2dKernelGradient.${blocked ? "blocked" : "packed"}`;
    check(chosen.length === 2 && chosen.every((name) => !packed || name === expected), `the kernels: ${chosen.join(", ")}`);
});

add("products with four values per texel and in blocks, as the direct kernels: matmul, batched and not, and dense, whole and in chunks", async ({ device, single, backend }) => {
    const random = new Random(37, "webgl packed products");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // Inner dimensions of 13 (a part of a texel) and 40, whole; a weight's gradient of 6 x 13
    // results, each a sum over the batch's 2 x 37 rows, in two chunks of 10 and 9 texels; and
    // every product in chunks of 2 texels or fewer where 1,000 pixels are aimed at. Blocks of 4 x 4
    // end in part: rows of 74, 7 and 6, columns of 5, 6 and 13. Each input is computed on the
    // device first, as in a model.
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
    // Bytes hold one value a texel: there the direct kernels run. Blocks need four draw buffers.
    const packed = device.target.texels !== "bytes";
    const blocked = packed && device.target.maxDrawBuffers >= 4;
    for (const kind of [...(blocked ? ["blocked", "blocked-test"] : []), ...(packed ? ["packed", "packed-test"] : []), "direct"]) {
        const kernels = Object.fromEntries(["matmul", "dense"].map((op) => [op, `${backend}.${op}.${kind}`]));
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    // (The weight's gradient reads its transpose as it is: matmulTransposed.)
    const productsOf = (on) => kernelsOf(on, graph, { fetches }, 2, {}, backend).nodes.filter((node) => /^(matmul|dense|matmulTransposed)$/.test(node.op)).map((node) => node.kernel);
    const chosen = productsOf(device);
    const kind = blocked ? ".blocked" : packed ? ".packed" : ".direct";
    check(chosen.length === 4 && chosen.every((name) => name.endsWith(kind)), `the kernels: ${chosen.join(", ")}`);
    // A device that draws one output at a time packs, without blocks.
    const one = productsOf(single);
    check(one.every((name) => name.endsWith(packed ? ".packed" : ".direct")), `the kernels drawing one output: ${one.join(", ")}`);
});

add("convolutions with four values per texel and in blocks, as the direct kernels: conv2d, conv2dBias, conv2dTranspose", async ({ device, single, backend }) => {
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
    // Bytes hold one value a texel: there the direct kernels run. Blocks (of widths 11, 6 and 5:
    // the last of each row in part) need four draw buffers.
    const packed = device.target.texels !== "bytes";
    const blocked = packed && device.target.maxDrawBuffers >= 4;
    for (const kind of [...(blocked ? ["blocked"] : []), ...(packed ? ["packed"] : []), "direct"]) {
        const kernels = Object.fromEntries(["conv2d", "conv2dBias", "conv2dTranspose"].map((op) => [op, `${backend}.${op}.${kind}`]));
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
    }
    const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => /conv/.test(node.op)).map((node) => node.kernel);
    const kind = blocked ? ".blocked" : packed ? ".packed" : ".direct";
    check(chosen.length === 3 && chosen.every((name) => name.endsWith(kind)), `the kernels: ${chosen.join(", ")}`);
    // A device that draws one output at a time has no blocks, even forced.
    const one = kernelsOf(single, graph, { fetches }, 2, {}, backend).nodes.filter((node) => /conv/.test(node.op)).map((node) => node.kernel);
    check(one.every((name) => name.endsWith(packed ? ".packed" : ".direct")), `the kernels drawing one output: ${one.join(", ")}`);
    let refused = null;
    try {
        kernelsOf(single, graph, { fetches }, 2, { "conv2d": `${backend}.conv2d.blocked` }, backend);
    } catch (error) {
        refused = error;
    }
    check(/cannot run op "conv2d" here/.test(refused?.message), `a forced blocked kernel is refused: ${refused?.message}`);
});

add("dilated and padded convolutions in every kind of kernel, grouped ones directly", async ({ device, backend }) => {
    const random = new Random(43, "webgl dilated convolutions");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const packed = device.target.texels !== "bytes";
    const blocked = packed && device.target.maxDrawBuffers >= 4;
    // [strides, padding, dilations, groups, pads]
    for (const settings of [[[2, 1], "valid", [1, 2], 1, [2, 1, 3, 0]], [[1, 1], "same", [2, 3], 1, null], [[1, 2], "same", [2, 1], 3, null]]) {
        const groups = settings[3];
        const { graph, ops } = newGraph();
        // 6 channels in, 9 out: rows that end in a part of a texel.
        const x = ops.mul(ops.input("x", [BATCH, 9, 11, 6]), 1.5);
        const kernel = ops.input("kernel", [3, 3, 6 / groups, 9]);
        const y = ops.conv2d(x, kernel, ...settings);
        const g = ops.input("g", y.shape);
        const fetches = [
            y,
            ops.relu(ops.add(ops.conv2d(ops.mul(x, 0.5), kernel, ...settings), ops.input("bias", [9]))),
            ops.conv2dTranspose(g, kernel, [9, 11], ...settings),
            ops.conv2dKernelGradient(x, g, [3, 3], ...settings)
        ];
        const gShape = [2, ...y.shape.slice(1)];
        const feeds = { "x": [numbers(1188), [2, 9, 11, 6]], "kernel": [numbers(54 * 9 / groups), [3, 3, 6 / groups, 9]], "g": [numbers(gShape.reduce((a, b) => a * b, 1)), gShape], "bias": [numbers(9), [9]] };
        const products = groups > 1 ? ["direct"] : [...(blocked ? ["blocked"] : []), ...(packed ? ["packed"] : []), "direct"];
        for (const kind of products) {
            const kernels = Object.fromEntries(["conv2d", "conv2dBias", "conv2dTranspose"].map((op) => [op, `${backend}.${op}.${kind}`]));
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, kernels });
        }
        const gradients = groups > 1 ? ["direct", "split"] : [...(blocked ? ["blocked", "blocked-test"] : []), ...(packed ? ["packed", "packed-test"] : []), "direct", "split"];
        for (const kind of gradients) {
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, "kernels": { "conv2dKernelGradient": `${backend}.conv2dKernelGradient.${kind}` } });
        }
        if (groups > 1) {
            const chosen = kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => /conv/.test(node.op)).map((node) => node.kernel);
            check(chosen.length === 4 && chosen.every((name) => name.endsWith(".direct") || name.endsWith(".split")), `grouped: ${chosen.join(", ")}`);
        }
    }
});

add("products of transposes read them as they are (matmulTransposed), directly, packed and in blocks, as the transposes and products", async ({ device, single, backend }) => {
    const random = new Random(41, "webgl transposed products");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // Each input computed on the device first, as in a model; then transposed into a product:
    // a (x^T g, a weight's gradient), b (g w^T), both, attention's keys (the last two of four
    // axes), and a batch moved to the front ([1, 0, 2]).
    const input = (name, shape) => ops.mul(ops.input(name, shape), 1.5);
    const x = ops.reshape(input("x", [BATCH, 37, 13]), [-1, 13]);
    const g = ops.reshape(input("g", [BATCH, 37, 6]), [-1, 6]);
    const w = input("w", [13, 6]);
    const p = input("p", [20, 6]);
    const v = input("v", [13, 20]);
    const q = input("q", [BATCH, 3, 7, 16]);
    const k = input("k", [BATCH, 3, 9, 16]);
    const t = input("t", [5, BATCH, 12]);
    const u = input("u", [12, 7]);
    const fetches = [
        ops.matmul(ops.transpose(x, [1, 0]), g),
        ops.matmul(g, ops.transpose(w, [1, 0])),
        ops.matmul(ops.transpose(p, [1, 0]), ops.transpose(v, [1, 0])),
        ops.matmul(q, ops.transpose(k, [0, 1, 3, 2])),
        ops.matmul(ops.transpose(t, [1, 0, 2]), u)
    ];
    const feeds = {
        "x": [numbers(962), [2, 37, 13]], "g": [numbers(444), [2, 37, 6]], "w": [numbers(78), [13, 6]],
        "p": [numbers(120), [20, 6]], "v": [numbers(260), [13, 20]], "q": [numbers(672), [2, 3, 7, 16]],
        "k": [numbers(864), [2, 3, 9, 16]], "t": [numbers(120), [5, 2, 12]], "u": [numbers(84), [12, 7]]
    };
    const packed = device.target.texels !== "bytes";
    const blocked = packed && device.target.maxDrawBuffers >= 4;
    for (const kind of [...(blocked ? ["blocked", "blocked-test"] : []), ...(packed ? ["packed", "packed-test"] : []), "direct"]) {
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, "kernels": { "matmulTransposed": `${backend}.matmulTransposed.${kind}` } });
    }
    // Without the rewrite: the transposes and products themselves.
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4, backend, "rewrites": false });
    for (const [on, kind] of [[device, blocked ? "blocked" : packed ? "packed" : "direct"], [single, packed ? "packed" : "direct"]]) {
        const nodes = kernelsOf(on, graph, { fetches }, 2, {}, backend).nodes;
        check(!nodes.some((node) => node.op === "transpose"), `no transposes: ${nodes.map((node) => node.op).join(", ")}`);
        // b of the second has 6 columns as read, 4 or more: in blocks too, where they pay.
        const products = nodes.filter((node) => node.op === "matmulTransposed").map((node) => node.kernel);
        check(products.length === 5 && products.every((name) => name.startsWith(`${backend}.matmulTransposed.`)), `the kernels: ${products.join(", ")}`);
        check(products.some((name) => name.endsWith(`.${kind}`)), `${kind} among the kernels: ${products.join(", ")}`);
    }
});
