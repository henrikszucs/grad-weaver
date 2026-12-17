// Times single kernels on the GPU: the work of a training step taken one op at a time, at the
// shapes of the cifar10-cnn benchmark (train.mjs) and the largest product of the cifar10 one, so
// that a faster kernel shows what it gains.
// Operands are variables kept on the device and only a sum is read back, so the time is the
// kernel's (and the sum's, which is measured on its own and taken off).
//
//   node tests/bench/kernels/kernels.mjs              every case
//   node tests/bench/kernels/kernels.mjs conv         only cases whose name has "conv"
//   node tests/bench/kernels/kernels.mjs --runs 50    runs per case (default 20)
//   node tests/bench/kernels/kernels.mjs --kernels conv2d=webgpu.conv2d.direct
//                                             forces kernels (comma-separated op=kernel), to compare
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

import webgpu from "../../../src/backend/webgpu/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";

const BATCH = 128;
// The convolution layers of cifar10-cnn: [height, width, in, out], 3 x 3 kernels, "same".
const LAYERS = [[32, 32, 3, 32], [16, 16, 32, 64], [8, 8, 64, 64]];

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
    ["maxPooling 1", (ops, v) => ops.reduceMax(ops.reshape(v("x", [BATCH, 32, 32, 32]), [BATCH, 16, 2, 16, 2, 32]), [2, 4])],
    ["matmul [128, 1024] x [1024, 64]", (ops, v) => ops.matmul(v("a", [BATCH, 1024]), v("b", [1024, 64]))],
    ["matmul [1024, 128] x [128, 64]", (ops, v) => ops.matmul(v("a", [1024, BATCH]), v("b", [BATCH, 64]))],
    // The first layer of the cifar10 benchmark, a network of Dense layers.
    ["matmul [128, 3072] x [3072, 512]", (ops, v) => ops.matmul(v("a", [BATCH, 3072]), v("b", [3072, 512]))]
];

function parseOptions(args) {
    const options = { "filter": null, "runs": 20, "kernels": {} };
    for (let index = 0; index < args.length; index++) {
        if (args[index] === "--runs") {
            options.runs = Number(args[++index]);
        } else if (args[index] === "--kernels") {
            options.kernels = Object.fromEntries((args[++index] ?? "").split(",").map((pair) => pair.split("=")));
        } else {
            options.filter = args[index];
        }
    }
    return options;
}

// Milliseconds per run of the step that sums what `build` computes.
async function time(device, build, runs, kernels = {}) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const variable = (name, shape) => ops.read(graph.addVariable(name, shape));
    const step = { "fetches": [ops.reduceSum(build(ops, variable))] };
    const store = new DeviceVariableStore(graph, device);
    const executable = new Executable(graph, step, { "backend": "webgpu", device, kernels });
    try {
        const once = async () => (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
        // Compiles the kernels, and lets the GPU reach its clocks.
        for (let index = 0; index < 3; index++) {
            await once();
        }
        const start = performance.now();
        for (let index = 0; index < runs; index++) {
            await once();
        }
        return (performance.now() - start) / runs;
    } finally {
        executable.dispose();
        store.dispose();
    }
}

const { filter, runs, kernels } = parseOptions(process.argv.slice(2));
if (!(await webgpu.isAvailable())) {
    console.log("No WebGPU here: nothing to time.");
    process.exit(0);
}
const device = await webgpu.createDevice({ "resource": "bench-kernels" });
// A step that only sums a small value: what every case pays besides its kernel.
const overhead = await time(device, (ops, v) => v("x", [16, 16]), runs);
console.log(`${runs} runs per case; a step's own cost (submit, sum, read back) of ${overhead.toFixed(3)} ms is taken off\n`);
console.log(`${"case".padEnd(36)}${"ms".padStart(10)}`);
for (const [name, build] of CASES.filter(([name]) => filter === null || name.includes(filter))) {
    const ms = await time(device, build, runs, kernels) - overhead;
    console.log(`${name.padEnd(36)}${ms.toFixed(3).padStart(10)}`);
}
device.destroy();
