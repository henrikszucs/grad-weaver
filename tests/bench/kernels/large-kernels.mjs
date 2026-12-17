// Times single WebGPU kernels at the shapes of the large networks (large.mjs), where kernels.mjs
// has those of cifar10-cnn: the gradient of GPT-2 small's embedding (scatterAdd of 4,096 rows of
// 768 floats into a table of 50,257 rows, batch 4 at context 1,024), and the softmax of Stable
// Diffusion's largest attention (8 heads of 4,096 x 4,096 scores a sample, for one sample and more),
// and softmax's other shapes: GPT-2's scores, rows along an inner axis, many short rows; and
// indexAdd, the gradient of a pad, flip or roll: of an image's rows (4 pictures of 512 x 512 and
// 64 channels, padded by 1), of a sequence's steps (4,096 of 768 floats), of few slices.
// Operands are variables kept on the device, filled with random values, and only the sum of the
// result's first elements is read back, so that the time is the kernel's (a step that reads a
// small sum is measured on its own and taken off).
//
//   node tests/bench/kernels/large-kernels.mjs               every case
//   node tests/bench/kernels/large-kernels.mjs softmax       only cases whose name has "softmax"
//   node tests/bench/kernels/large-kernels.mjs --runs 20     runs per case (default 10)
//   node tests/bench/kernels/large-kernels.mjs --kernels scatterAdd=webgpu.scatterAdd.direct,indexAdd=webgpu.indexAdd.direct
//                                             forces kernels (comma-separated op=kernel), to compare
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

import webgpu from "../../../src/backend/webgpu/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { sizeOf } from "../../../src/core/graph/shape.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";

const VOCABULARY = 50257;
const WIDTH = 768;

// Each case: its name, and the value it computes from variables made by `v(name, shape, dtype,
// below)`: floats between -1 and 1, or whole numbers below `below`.
const scatter = (positions) => (ops, v) => ops.scatterAdd(v("indices", [positions], "int32", VOCABULARY), v("values", [positions, WIDTH]), VOCABULARY);
const CASES = [
    ["scatterAdd 4096 x 768 into 50257", scatter(4096)],
    ["scatterAdd 16384 x 768 into 50257", scatter(16384)],
    ["scatterAdd 4096 into 50257, 16 tokens", (ops, v) => ops.scatterAdd(v("indices", [4096], "int32", 16), v("values", [4096, WIDTH]), VOCABULARY)],
    ["softmax [1, 8, 1024, 1024]", (ops, v) => ops.softmax(v("x", [1, 8, 1024, 1024]), 3)],
    ["softmax [1, 8, 4096, 4096]", (ops, v) => ops.softmax(v("x", [1, 8, 4096, 4096]), 3)],
    ["softmax [2, 8, 4096, 4096]", (ops, v) => ops.softmax(v("x", [2, 8, 4096, 4096]), 3)],
    ["softmax [4, 8, 4096, 4096]", (ops, v) => ops.softmax(v("x", [4, 8, 4096, 4096]), 3)],
    ["softmax [8, 4096, 4096], axis 1", (ops, v) => ops.softmax(v("x", [8, 4096, 4096]), 1)],
    ["logSoftmax [4096, 50257]", (ops, v) => ops.logSoftmax(v("x", [4096, VOCABULARY]), 1)],
    ["softmax [1, 50257]", (ops, v) => ops.softmax(v("x", [1, VOCABULARY]), 1)],
    ["softmax [65536, 64]", (ops, v) => ops.softmax(v("x", [65536, 64]), 1)],
    ["indexAdd [4, 514, 512, 64] into 512 rows", (ops, v) => ops.indexAdd(v("values", [4, 514, 512, 64]), v("indices", [514], "int32", 512), 1, 512)],
    ["indexAdd [4, 4096, 768] into 4096 steps", (ops, v) => ops.indexAdd(v("values", [4, 4096, 768]), v("indices", [4096], "int32", 4096), 1, 4096)],
    ["indexAdd [4096, 768] into 768, last axis", (ops, v) => ops.indexAdd(v("values", [4096, 768]), v("indices", [768], "int32", 768), 1, 768)],
    ["indexAdd [64, 34, 32, 64] into 32 rows", (ops, v) => ops.indexAdd(v("values", [64, 34, 32, 64]), v("indices", [34], "int32", 32), 1, 32)]
];

function parseOptions(args) {
    const options = { "filter": null, "runs": 10, "kernels": {} };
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

// Random values from a seed (a linear congruential generator: the values only have to differ).
function valuesOf(shape, dtype, below) {
    const data = dtype === "int32" ? new Int32Array(sizeOf(shape)) : new Float32Array(sizeOf(shape));
    let state = 12345;
    for (let index = 0; index < data.length; index++) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        data[index] = dtype === "int32" ? state % below : state / 2 ** 31 - 1;
    }
    return data;
}

// Milliseconds per run of the step that sums the first elements of what `build` computes.
async function time(device, build, runs, kernels = {}) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const made = [];
    const variable = (name, shape, dtype = "float32", below = 0) => {
        made.push([name, valuesOf(shape, dtype, below)]);
        return ops.read(graph.addVariable(name, shape, { dtype, "trainable": false }));
    };
    const value = build(ops, variable);
    const step = { "fetches": [ops.reduceSum(ops.slice(ops.reshape(value, [sizeOf(value.shape)]), 0, 0, 16))] };
    const store = new DeviceVariableStore(graph, device);
    made.forEach(([name, data]) => store.place(name, data));
    const executable = new Executable(graph, step, { "backend": "webgpu", device, kernels });
    try {
        const once = async () => (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
        // Compiles the kernels, and lets the GPU reach its clocks.
        for (let index = 0; index < 3; index++) {
            await once();
        }
        const times = [];
        for (let index = 0; index < runs; index++) {
            const start = performance.now();
            await once();
            times.push(performance.now() - start);
        }
        times.sort((a, b) => a - b);
        return { "mean": times.reduce((sum, ms) => sum + ms, 0) / runs, "least": times[0], "kernels": executable.plan().nodes.map((node) => node.kernel).filter((name) => name && !/reduceSum|slice/.test(name)) };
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
const device = await webgpu.createDevice({ "resource": "bench-large-kernels" });
// A step that only sums a small value: what every case pays besides its kernel.
const overhead = await time(device, (ops, v) => v("x", [16, 16]), runs);
console.log(`${runs} runs per case; a step's own cost (submit, sum, read back) of ${overhead.mean.toFixed(3)} ms is taken off\n`);
console.log(`${"case".padEnd(40)}${"ms".padStart(10)}${"least".padStart(10)}  kernel`);
for (const [name, build] of CASES.filter(([name]) => filter === null || name.includes(filter))) {
    try {
        const timed = await time(device, build, runs, kernels);
        console.log(`${name.padEnd(40)}${(timed.mean - overhead.mean).toFixed(3).padStart(10)}${(timed.least - overhead.least).toFixed(3).padStart(10)}  ${timed.kernels.join(", ")}`);
    } catch (error) {
        console.log(`${name.padEnd(40)}  failed: ${error.message}`);
    }
}
device.destroy();
