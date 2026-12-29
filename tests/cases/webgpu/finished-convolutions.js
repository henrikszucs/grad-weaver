// GPU cases: convolutions finished by the element-wise work after them (src/core/compiler/
// epilogues.js, src/backend/webgpu/kernels/finished.js, src/backend/webgpu/shaders/finish.js): a
// conv2d, conv2dBias or conv2dTranspose of float32 whose result only one fused group of its shape
// reads, that group's work done as the convolution stores its results, on the kernel the
// convolution would run alone (tiled, depthwise, direct). A batch normalization of a prediction
// with its activation, a residual added, a bias's work, a gradient into an image with an
// activation's gradient; work that reads values through a broadcast and writes two outputs; a plan
// of a second batch size (whose "webgpu" sources serve any); and those the plan runs apart: a
// result fetched too, work of a larger shape, a strided transpose by phases, a split sum. Each
// against the interpreter, and its plan's kernels. They run on the backend of the cases
// ("webgpu", or "vulkan" and "cuda", which finish them too).

import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { agree, caseList, check, compare, gpuBackend, kernelsOf, newGraph } from "./checks.js";

export const { cases, add } = caseList();

// Numbers from a seed, in [-1, 1).
export function numbers(count, seed) {
    let state = seed * 7919 + 17;
    return Array.from({ "length": count }, () => {
        state = (state * 1103515245 + 12345) % 2147483648;
        return 2 * (state / 2147483648) - 1;
    });
}

const sizeOf = (shape) => shape.reduce((a, b) => a * b, 1);

// A graph and its feeds, with input(name, shape, seed): an input of float32 numbers from a seed.
export function graphWithFeeds() {
    const { graph, ops } = newGraph();
    const feeds = {};
    const input = (name, shape, seed) => {
        feeds[name] = [numbers(sizeOf(shape), seed), shape, "float32"];
        return ops.input(name, shape, "float32");
    };
    return { graph, ops, feeds, input };
}

// The plan's lines "op: kernel" of a step.
export const linesOf = (device, graph, step) => kernelsOf(device, graph, step).nodes.map((node) => `${node.op}: ${node.kernel}`);

// Checks that the plan's finished units are of `expected` (their products' ops, in order).
export function finishedAre(lines, expected, label) {
    const finished = lines.filter((line) => line.endsWith(".finished")).map((line) => line.split(":")[0]);
    check(finished.length === expected.length && finished.every((line, k) => line.startsWith(`fused(${expected[k]},`)), `${label}: finished ${finished.join("; ") || "nothing"}, not ${expected.join(", ")}: ${lines.join("; ")}`);
}

// x * relu6(x + 3) / 6, MobileNet-V3's activation.
const hardSwish = (ops, x) => ops.div(ops.mul(x, ops.minimum(ops.relu(ops.add(x, 3)), 6)), 6);

add("convolutions finished by the work after them agree with the interpreter: a batch normalization and its activation, a residual, a bias's work; tiled, depthwise and direct", async ({ device }) => {
    const { graph, ops, feeds, input } = graphWithFeeds();
    const x = input("x", [3, 10, 11, 12], 1);
    // Tiled: 330 positions by 20 channels, neither a multiple of a tile; a batch normalization of a
    // prediction (a channel's scale and shift) and MobileNet-V3's activation.
    const normalized = hardSwish(ops, ops.add(ops.mul(ops.conv2d(x, input("k", [3, 3, 12, 20], 2), [1, 1], "same"), input("scale", [20], 3)), input("shift", [20], 4)));
    // Depthwise of stride 1 with a residual; of stride 2 with swish.
    const depthwise = ops.add(ops.mul(ops.conv2d(normalized, input("dk", [3, 3, 1, 20], 5), [1, 1], "same", [1, 1], 20), 0.5), normalized);
    const strided = ops.conv2d(depthwise, input("sk", [5, 5, 1, 20], 6), [2, 2], "same", [1, 1], 20);
    const swish = ops.mul(strided, ops.sigmoid(strided));
    // Direct: groups of 10 channels; then a bias and tanh (conv2dBias on the tiled kernel).
    const grouped = ops.relu(ops.conv2d(swish, input("gk", [1, 1, 10, 20], 7), [1, 1], "valid", [1, 1], 2));
    const biased = ops.tanh(ops.add(ops.conv2d(grouped, input("pk", [3, 3, 20, 8], 8), [1, 1], "same"), input("bias", [8], 9)));
    const step = { "fetches": [biased] };
    finishedAre(linesOf(device, graph, step), ["conv2d", "conv2d", "conv2d", "conv2d", "conv2dBias"], "plan");
    // Five convolutions in a row, each adding float32's error to the last's.
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 1e-4 });
});

add("gradients into images finished by an activation's gradient agree with the interpreter: the tiled, depthwise and direct transposes", async ({ device }) => {
    const { graph, ops, feeds, input } = graphWithFeeds();
    // The gradient times relu's, tanh's and swish's gradients at the values before them.
    const reluGradient = (gradient, before) => ops.select(ops.greater(before, 0), gradient, ops.mul(gradient, 0));
    const tanhGradient = (gradient, before) => ops.mul(gradient, ops.sub(1, ops.square(ops.tanh(before))));
    const swishGradient = (gradient, before) => {
        const s = ops.sigmoid(before);
        return ops.mul(gradient, ops.add(s, ops.mul(before, ops.mul(s, ops.sub(1, s)))));
    };
    // Tiled: [2, 9, 9, 16] from a gradient of 24 channels.
    const tiled = reluGradient(ops.conv2dTranspose(input("g0", [2, 9, 9, 24], 1), input("k0", [3, 3, 16, 24], 2), [9, 9], [1, 1], "same"), input("h0", [2, 9, 9, 16], 3));
    // Depthwise of stride 1: 16 channels, each its own.
    const depthwise = tanhGradient(ops.conv2dTranspose(input("g1", [2, 9, 9, 16], 4), input("k1", [3, 3, 1, 16], 5), [9, 9], [1, 1], "same", [1, 1], 16), input("h1", [2, 9, 9, 16], 6));
    // Depthwise of stride 2: the direct kernel.
    const direct = swishGradient(ops.conv2dTranspose(input("g2", [2, 5, 5, 16], 7), input("k2", [3, 3, 1, 16], 8), [9, 9], [2, 2], "same", [1, 1], 16), input("h2", [2, 9, 9, 16], 9));
    const step = { "fetches": [tiled, depthwise, direct] };
    const lines = linesOf(device, graph, step);
    finishedAre(lines, ["conv2dTranspose", "conv2dTranspose", "conv2dTranspose"], "plan");
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 1e-5 });
});

add("a convolution finished by work that reads values through broadcasts (a sample's channels, a position's, a scalar) and writes two outputs, one of them bool, agrees with the interpreter", async ({ device }) => {
    const { graph, ops, feeds, input } = graphWithFeeds();
    const conv = ops.conv2d(input("x", [2, 6, 7, 8], 1), input("k", [3, 3, 8, 12], 2), [1, 1], "same");
    const scaled = ops.add(ops.mul(ops.mul(conv, input("perSample", [2, 1, 1, 12], 3)), input("perPosition", [2, 6, 7, 1], 4)), input("scalar", [], 5));
    const step = { "fetches": [ops.relu(scaled), ops.greater(scaled, 0)] };
    finishedAre(linesOf(device, graph, step), ["conv2d"], "plan");
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 1e-5 });
});

add("finished convolutions of a plan of a second batch size agree with the interpreter", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 7, 7, 8], "float32");
    const k = ops.input("k", [3, 3, 8, 12], "float32");
    const dk = ops.input("dk", [3, 3, 1, 12], "float32");
    // A product finished by a bias and relu (not conv2dBias: a scalar), a depthwise one of stride 2 by swish.
    const first = ops.relu(ops.add(ops.conv2d(x, k, [1, 1], "same"), 0.25));
    const strided = ops.conv2d(first, dk, [2, 2], "same", [1, 1], 12);
    const step = { "fetches": [ops.tanh(first), ops.mul(strided, ops.sigmoid(strided))] };
    finishedAre(kernelsOf(device, graph, step, 5).nodes.map((node) => `${node.op}: ${node.kernel}`), ["conv2d", "conv2d"], "plan at batch 5");
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device });
    const reference = new VariableStore(graph);
    const variables = new DeviceVariableStore(graph, device);
    const kernel = new Tensor(numbers(3 * 3 * 8 * 12, 2), [3, 3, 8, 12]);
    const depthwise = new Tensor(numbers(3 * 3 * 12, 3), [3, 3, 1, 12]);
    try {
        // The first batch size's plan, then plans of others (on "webgpu", sources that serve any).
        for (const batch of [2, 5, 3]) {
            const image = new Tensor(numbers(batch * 7 * 7 * 8, batch), [batch, 7, 7, 8]);
            const feeds = { "x": image, "k": kernel, "dk": depthwise };
            const expected = run(graph, { feeds, "fetches": step.fetches, "variables": reference });
            const actual = await executable.run({ feeds, variables });
            actual.forEach((tensor, index) => agree(tensor[VALUES], expected[index][VALUES], "float32", 1e-5, `batch ${batch}, fetch ${index}`));
            [image, ...actual, ...expected].forEach((tensor) => tensor.dispose());
        }
    } finally {
        executable.dispose();
        variables.dispose();
        kernel.dispose();
        depthwise.dispose();
    }
});

add("convolutions the plan runs apart from the work after them (a result fetched too, work of a larger shape, a strided transpose by phases, a split sum) agree with the interpreter", async ({ device }) => {
    const { graph, ops, feeds, input } = graphWithFeeds();
    // A result fetched too.
    const fetched = ops.conv2d(input("x0", [2, 6, 6, 8], 1), input("k0", [3, 3, 8, 12], 2), [1, 1], "same");
    // A scale of [2, 1, 1, 12] multiplied into a map of [2, 6, 6, 12]: each result read 36 times.
    const squeezed = ops.conv2d(input("x1", [2, 1, 1, 8], 3), input("k1", [1, 1, 8, 12], 4), [1, 1], "valid");
    const excited = ops.mul(squeezed, input("map", [2, 6, 6, 12], 5));
    // A strided transpose of 12 channels: by phases, which take no finish.
    const phases = ops.relu(ops.conv2dTranspose(input("g", [2, 3, 3, 8], 6), input("k2", [3, 3, 12, 8], 7), [6, 6], [2, 2], "same"));
    // 16 positions of 32 channels, each a sum of 4,096 (2^21 multiplications, where splitting starts
    // to pay): a tile, its sums split into chunks that run side by side and are added in a second
    // pass, which takes no finish.
    const split = ops.relu(ops.conv2d(input("x3", [1, 4, 4, 4096], 8), input("k3", [1, 1, 4096, 32], 9), [1, 1], "valid"));
    const step = { "fetches": [fetched, ops.relu(fetched), excited, phases, split] };
    const lines = linesOf(device, graph, step);
    finishedAre(lines, [], "plan");
    check(lines.some((line) => line.endsWith("conv2dTranspose.phases")), `the transpose by phases: ${lines.join("; ")}`);
    check(lines.some((line) => line.endsWith("conv2d.split")), `the split sum: ${lines.join("; ")}`);
    // The split sums of 4,096 terms, in another order than the interpreter's.
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 1e-4 });
});
