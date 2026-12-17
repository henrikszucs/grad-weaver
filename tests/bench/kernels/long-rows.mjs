// Times the WebGPU kernels that take an invocation per row, each walking a row of its own, at
// many long rows: softmax and logSoftmax (the kernels of an invocation per row, forced: kernel
// selection takes a workgroup per row here), argMax, cumulativeSum, the reductions, variance and
// normalize, over the last axis of [1, 8, 4096, 4096] and [2, 8, 4096, 4096] (the scores of Stable
// Diffusion's largest attention for one sample and two: 32,768 and 65,536 rows of 4,096), of
// 65,536 rows of 512 and of 262,144 rows of 256 and of 128. Rows of neighbouring elements walked
// at once slow each other: a dispatch of 65,536 such rows took 4 to 8 times a dispatch of 32,768,
// not 2 times, so these kernels walk many long rows in bands, a dispatch each (rowBands() in
// src/backend/webgpu/wgsl/indexing.js; the reductions where a result has an invocation, up to 256
// elements; variance and normalize have passes of their own and no such growth). To see the
// effect itself, a case also runs as parts: the same rows as values of 16,384 rows each, a
// dispatch per value. Operands and timing as large-kernels.mjs.
//
//   node tests/bench/kernels/long-rows.mjs                   every case
//   node tests/bench/kernels/long-rows.mjs cumulativeSum     only cases whose name has "cumulativeSum"
//   node tests/bench/kernels/long-rows.mjs --runs 20         runs per case (default 10)
//   node tests/bench/kernels/long-rows.mjs --kernels softmax=webgpu.softmax.shared
//                                             forces other kernels (comma-separated op=kernel)
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

import webgpu from "../../../src/backend/webgpu/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { sizeOf } from "../../../src/core/graph/shape.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";

// What each op computes of a value over its last axis.
const OPS = {
    "softmax": (ops, x) => ops.softmax(x, -1),
    "logSoftmax": (ops, x) => ops.logSoftmax(x, -1),
    "argMax": (ops, x) => ops.cast(ops.argMax(x, -1), "float32"),
    "cumulativeSum": (ops, x) => ops.cumulativeSum(x, -1),
    "reduceMean": (ops, x) => ops.reduceMean(x, [-1]),
    "reduceMax": (ops, x) => ops.reduceMax(x, [-1]),
    "variance": (ops, x) => ops.variance(x, [-1]),
    "normalize": (ops, x, v) => ops.normalize(x, v("scale", [x.shape.at(-1)]), v("bias", [x.shape.at(-1)]), [-1], 1e-5)
};
const SHAPES = [[1, 8, 4096, 4096], [2, 8, 4096, 4096], [65536, 512], [262144, 256], [262144, 128]];
const PART = 16384;
// The kernels of an invocation per row, where selection would take another.
const FORCED = { "softmax": "webgpu.softmax.rows", "logSoftmax": "webgpu.logSoftmax.rows" };

// Each case: its name, and the value it computes from variables made by `v(name, shape)`.
const CASES = Object.entries(OPS).flatMap(([op, build]) => SHAPES.flatMap((shape) => {
    const length = shape.at(-1);
    const rows = sizeOf(shape) / length;
    // The same rows as values of PART rows each: the first elements of each part's result, added up.
    const parts = (ops, v) => Array.from({ "length": rows / PART }, (_, part) => {
        const result = build(ops, v(`x${part}`, [PART, length]), v);
        return ops.slice(ops.reshape(result, [sizeOf(result.shape)]), 0, 0, 16);
    }).reduce((sum, part) => ops.add(sum, part));
    return [[`${op} [${shape.join(", ")}]`, (ops, v) => build(ops, v("x", shape), v)], [`${op} [${shape.join(", ")}], in parts`, parts]];
}));

function parseOptions(args) {
    const options = { "filter": null, "runs": 10, "kernels": { ...FORCED } };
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
    const variables = new Map();
    const variable = (name, shape, dtype = "float32", below = 0) => {
        if (!variables.has(name)) {
            made.push([name, valuesOf(shape, dtype, below)]);
            variables.set(name, graph.addVariable(name, shape, { dtype, "trainable": false }));
        }
        return ops.read(variables.get(name));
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
const device = await webgpu.createDevice({ "resource": "bench-long-rows" });
// A step that only sums a small value: what every case pays besides its kernel.
const overhead = await time(device, (ops, v) => v("x", [16, 16]), runs);
console.log(`${runs} runs per case; a step's own cost (submit, sum, read back) of ${overhead.mean.toFixed(3)} ms is taken off\n`);
console.log(`${"case".padEnd(48)}${"ms".padStart(10)}${"least".padStart(10)}  kernel`);
for (const [name, build] of CASES.filter(([name]) => filter === null || name.includes(filter))) {
    try {
        const timed = await time(device, build, runs, kernels);
        console.log(`${name.padEnd(48)}${(timed.mean - overhead.mean).toFixed(3).padStart(10)}${(timed.least - overhead.least).toFixed(3).padStart(10)}  ${[...new Set(timed.kernels)].join(", ")}`);
    } catch (error) {
        console.log(`${name.padEnd(48)}  failed: ${error.message}`);
    }
}
device.destroy();
