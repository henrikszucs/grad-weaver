// The page of browser-kernels.mjs: times single kernels on a WebGL device, from the sources (src/):
// the work of a training step of mnist-cnn and the products of one of shakespeare (workloads.mjs)
// taken one op at a time, at their shapes.
// Operands are variables kept on the device, of random values (a GPU may compress memory, and
// zeros compress so well that reading them is faster than reading values), and only a sum is read
// back; each draw is timed on the GPU (browser-timing.mjs). It sets window.kernelCases (the cases' names) and
// window.timeKernel(name, backend, { runs, kernels }), which resolves to { programs } (per run,
// as perProgram() gives them, the sum's draws among them) or { skipped }.

import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Random } from "../../../src/core/random.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { perProgram, startTiming, stopTiming } from "./browser-timing.mjs";

const BATCH = 128;
// The convolution layers of mnist-cnn: [height, width, in, out], 3 x 3 kernels, "same".
const LAYERS = [[28, 28, 1, 32], [14, 14, 32, 64]];

// Each case: its name, and the value it computes from variables made by `v(name, shape)`.
const CASES = [
    ...LAYERS.flatMap(([height, width, inChannels, outChannels], index) => {
        const image = [BATCH, height, width, inChannels];
        const kernel = [3, 3, inChannels, outChannels];
        const result = [BATCH, height, width, outChannels];
        return [
            [`conv2d ${index + 1}`, (ops, v) => ops.conv2d(v("x", image), v("k", kernel), [1, 1], "same")],
            [`conv2dTranspose ${index + 1}`, (ops, v) => ops.conv2dTranspose(v("g", result), v("k", kernel), [height, width], [1, 1], "same")],
            [`conv2dKernelGradient ${index + 1}`, (ops, v) => ops.conv2dKernelGradient(v("x", image), v("g", result), [3, 3], [1, 1], "same")]
        ];
    }),
    // The pooling of the first layer: windows of 2 x 2 as a reshape and a largest value.
    ["maxPooling 1", (ops, v) => ops.reduceMax(ops.reshape(v("x", [BATCH, 28, 28, 32]), [BATCH, 14, 2, 14, 2, 32]), [2, 4])],
    // The bias gradients of the first convolution and of a shakespeare Dense layer: few long sums.
    ["reduceSum [128, 28, 28, 32] to [32]", (ops, v) => ops.reduceSum(v("x", [BATCH, 28, 28, 32]), [0, 1, 2])],
    ["reduceSum [4096, 64] to [64]", (ops, v) => ops.reduceSum(v("x", [4096, 64]), [0])],
    ["matmul [128, 3136] x [3136, 64]", (ops, v) => ops.matmul(v("a", [BATCH, 3136]), v("b", [3136, 64]))],
    ["matmul [3136, 128] x [128, 64]", (ops, v) => ops.matmul(v("a", [3136, BATCH]), v("b", [BATCH, 64]))],
    // shakespeare's: a batch of 64 windows of 64 characters, of width 64 (4 heads of 16), and its
    // Dense layers of 256. A layer's product, its weight's gradient, attention's two products.
    ["matmul [4096, 64] x [64, 256]", (ops, v) => ops.matmul(v("a", [4096, 64]), v("b", [64, 256]))],
    ["matmul [4096, 256] x [256, 64]", (ops, v) => ops.matmul(v("a", [4096, 256]), v("b", [256, 64]))],
    ["matmul [64, 4096] x [4096, 64]", (ops, v) => ops.matmul(v("a", [64, 4096]), v("b", [4096, 64]))],
    ["matmul [256, 4096] x [4096, 64]", (ops, v) => ops.matmul(v("a", [256, 4096]), v("b", [4096, 64]))],
    ["matmul [64, 4, 64, 16] x [64, 4, 16, 64]", (ops, v) => ops.matmul(v("a", [64, 4, 64, 16]), v("b", [64, 4, 16, 64]))],
    ["matmul [64, 4, 64, 64] x [64, 4, 64, 16]", (ops, v) => ops.matmul(v("a", [64, 4, 64, 64]), v("b", [64, 4, 64, 16]))]
];

window.kernelCases = CASES.map(([name]) => name);

window.timeKernel = async (name, backend, { runs, kernels = {} }) => {
    const module = { webgl, webgl2 }[backend];
    if (!(await module.isAvailable())) {
        return { "skipped": `"${backend}" is not available in this browser` };
    }
    const build = CASES.find(([each]) => each === name)[1];
    const device = await module.createDevice({ "resource": "bench-kernels" });
    const graph = new Graph();
    const ops = createBuilder(graph);
    const variable = (label, shape) => ops.read(graph.addVariable(label, shape));
    const step = { "fetches": [ops.reduceSum(build(ops, variable))] };
    const store = new DeviceVariableStore(graph, device);
    const random = new Random(1, "browser kernels");
    for (const [label, { shape }] of graph.variables) {
        store.set(label, Float32Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => random.normal()));
    }
    const executable = new Executable(graph, step, { backend, device, kernels });
    try {
        const once = async () => (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
        // Compiles the kernels, and lets the GPU reach its clocks.
        for (let index = 0; index < 3; index++) {
            await once();
        }
        startTiming();
        for (let index = 0; index < runs; index++) {
            await once();
        }
        const { draws, "timed": any, disjoint } = await stopTiming();
        if (!any) {
            return { "skipped": `"${backend}" has no timer queries in this browser` };
        }
        return { "programs": perProgram(draws, runs), disjoint };
    } finally {
        executable.dispose();
        store.dispose();
        device.destroy();
    }
};
