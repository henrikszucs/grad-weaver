// Times conv3d, its input gradient (conv3dTranspose) and its kernel gradient (conv3dKernelGradient),
// which are composite: a conv2d (or its transpose, or kernel gradient) per depth tap of the
// kernel, on the depths the tap reads, picked and put into the batch, then put back and added
// (docs/plans/2026-12-07-ops-and-layers.md, step 6). Beside them, the 2-D work alone (a conv2d
// per depth tap of the whole volume, without the picking and the placing) and a direct loop over
// the volume in plain JavaScript on one thread, of the kind a kernel of conv3d's own would start
// from: what the decomposition's copies cost, and whether a direct kernel would pay.
// The operands are variables kept on the device, of random values; only a sum is read back: for
// each case, a step that sums a variable of the shape of its result is measured too, and its time
// taken off.
//
//   node tests/bench/kernels/conv3d.mjs                        every layer, on "js" and "wasm", 1 thread and 8
//   node tests/bench/kernels/conv3d.mjs 16x28x28               only layers whose name has "16x28x28"
//   node tests/bench/kernels/conv3d.mjs --threads 1,4          these numbers of threads
//   node tests/bench/kernels/conv3d.mjs --backends webgpu      these backends (js, wasm, webgpu; comma-separated)
//   node tests/bench/kernels/conv3d.mjs --batch 4              volumes per step (default 2)
//   node tests/bench/kernels/conv3d.mjs --runs 9               runs per case (default 5), the median
//   node tests/bench/kernels/conv3d.mjs --no-direct            without the direct loop
//
// It uses the sources (src/), not the build: it times ops, which users do not call.

import js from "../../../src/backend/js/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { storeFor } from "../../../src/model/replica.js";

const BACKENDS = { js, wasm, webgpu };
const CPU = new Set(["js", "wasm"]);

// Layers of video networks, 3 x 3 x 3 kernels, "same": [depth, height, width, channels,
// filters, stride]. A first layer of few channels (C3D's, smaller), middle ones, a strided one.
const LAYERS = [[16, 56, 56, 3, 16, 1], [16, 28, 28, 32, 64, 1], [8, 14, 14, 128, 128, 1], [8, 32, 32, 16, 32, 2]];

const nameOf = ([depth, height, width, channels, filters, stride]) => `${depth}x${height}x${width}x${channels}>${filters}/${stride}`;

// Each case of a layer: the value it computes from variables made by `v(name, shape)`.
function casesOf([depth, height, width, channels, filters, stride], batch) {
    const volume = [batch, depth, height, width, channels];
    const out = [batch, ...[depth, height, width].map((size) => Math.ceil(size / stride)), filters];
    const kernel = [3, 3, 3, channels, filters];
    const strides = [stride, stride, stride];
    return {
        "conv3d": (ops, v) => ops.conv3d(v("x", volume), v("k", kernel), strides, "same"),
        "transpose": (ops, v) => ops.conv3dTranspose(v("g", out), v("k", kernel), [depth, height, width], strides, "same"),
        "kernel grad": (ops, v) => ops.conv3dKernelGradient(v("x", volume), v("g", out), [3, 3, 3], strides, "same"),
        // A conv2d per depth tap of every depth (each its own kernel, so that none is merged), added.
        "2-D taps": (ops, v) => {
            const images = ops.reshape(v("x", volume), [-1, height, width, channels]);
            const taps = [0, 1, 2].map((t) => ops.conv2d(images, v(`k${t}`, [3, 3, channels, filters]), [stride, stride], "same"));
            return taps.reduce((total, tap) => ops.add(total, tap));
        }
    };
}

/**
 * conv3d done directly, "same" with strides, in doubles: for each result position its taps once,
 * then for each tap and input channel, the products with every filter's weight (contiguous)
 * added to the position's sums. On the calling thread.
 */
function direct([depth, height, width, channels, filters, stride], batch, x, kernel) {
    const sizes = [depth, height, width];
    const outs = sizes.map((size) => Math.ceil(size / stride));
    const before = sizes.map((size, axis) => Math.floor(Math.max((outs[axis] - 1) * stride + 3 - size, 0) / 2));
    const result = new Float32Array(batch * outs[0] * outs[1] * outs[2] * filters);
    const sums = new Float64Array(filters);
    let at = 0;
    for (let b = 0; b < batch; b++) {
        for (let od = 0; od < outs[0]; od++) {
            for (let oh = 0; oh < outs[1]; oh++) {
                for (let ow = 0; ow < outs[2]; ow++) {
                    sums.fill(0);
                    for (let d = 0; d < 3; d++) {
                        const id = od * stride + d - before[0];
                        if (id < 0 || id >= depth) {
                            continue;
                        }
                        for (let i = 0; i < 3; i++) {
                            const ih = oh * stride + i - before[1];
                            if (ih < 0 || ih >= height) {
                                continue;
                            }
                            for (let j = 0; j < 3; j++) {
                                const iw = ow * stride + j - before[2];
                                if (iw < 0 || iw >= width) {
                                    continue;
                                }
                                const input = (((b * depth + id) * height + ih) * width + iw) * channels;
                                const weights = ((d * 3 + i) * 3 + j) * channels * filters;
                                for (let c = 0; c < channels; c++) {
                                    const value = x[input + c];
                                    const row = weights + c * filters;
                                    for (let o = 0; o < filters; o++) {
                                        sums[o] += value * kernel[row + o];
                                    }
                                }
                            }
                        }
                    }
                    for (let o = 0; o < filters; o++) {
                        result[at++] = sums[o];
                    }
                }
            }
        }
    }
    return result;
}

function parseOptions(args) {
    const options = { "filter": null, "runs": 5, "threads": [1, 8], "backends": ["js", "wasm"], "batch": 2, "direct": true };
    for (let index = 0; index < args.length; index++) {
        if (args[index] === "--runs") {
            options.runs = Number(args[++index]);
        } else if (args[index] === "--threads") {
            options.threads = (args[++index] ?? "").split(",").map(Number);
        } else if (args[index] === "--backends") {
            options.backends = (args[++index] ?? "").split(",");
        } else if (args[index] === "--batch") {
            options.batch = Number(args[++index]);
        } else if (args[index] === "--no-direct") {
            options.direct = false;
        } else {
            options.filter = args[index];
        }
    }
    return options;
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];

// The median milliseconds of a step that sums what `build` computes, and the shape of what it sums.
async function time(backend, device, build, { runs }) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const shapes = new Map();
    const variable = (name, shape) => {
        shapes.set(name, shape);
        return ops.read(graph.addVariable(name, shape));
    };
    const value = build(ops, variable);
    const step = { "fetches": [ops.reduceSum(value)] };
    const store = storeFor(graph, device);
    const random = new Random(7, "conv3d");
    for (const [name, shape] of shapes) {
        await store.set(name, Float32Array.from({ "length": shape.reduce((a, b) => a * b) }, () => random.normal()));
    }
    const executable = new Executable(graph, step, { backend, device });
    try {
        const times = [];
        for (let index = 0; index < runs + 2; index++) {
            const start = performance.now();
            (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
            times.push(performance.now() - start);
        }
        // The first two runs prepare the plan, compile and warm the code up.
        return { "ms": median(times.slice(2)), "shape": value.shape };
    } finally {
        executable.dispose();
        store.dispose?.();
    }
}

const options = parseOptions(process.argv.slice(2));
const layers = LAYERS.filter((layer) => options.filter === null || nameOf(layer).includes(options.filter));
const CASES = ["conv3d", "transpose", "kernel grad", "2-D taps"];
console.log(`batch ${options.batch}, 3 x 3 x 3 kernels, "same"; ${options.runs} runs per case, the median; a step's own cost (a sum of a value of the result's shape) is taken off\n`);
console.log(`${"".padEnd(16)}${"layer".padEnd(24)}${CASES.map((name) => name.padStart(13)).join("")}`);
if (options.direct) {
    const random = new Random(8, "conv3d direct");
    for (const layer of layers) {
        const [depth, height, width, channels, filters] = layer;
        const x = Float32Array.from({ "length": options.batch * depth * height * width * channels }, () => random.normal());
        const kernel = Float32Array.from({ "length": 27 * channels * filters }, () => random.normal());
        const times = [];
        for (let index = 0; index < options.runs + 1; index++) {
            const start = performance.now();
            direct(layer, options.batch, x, kernel);
            times.push(performance.now() - start);
        }
        console.log(`${"direct loop".padEnd(16)}${nameOf(layer).padEnd(24)}${median(times.slice(1)).toFixed(1).padStart(13)}`);
    }
}
for (const backend of options.backends) {
    if (!(await BACKENDS[backend].isAvailable())) {
        console.log(`${backend.padEnd(16)}not available here`);
        continue;
    }
    for (const threads of CPU.has(backend) ? options.threads : [1]) {
        const device = await BACKENDS[backend].createDevice({ "resource": `conv3d-${backend}-${threads}`, "options": CPU.has(backend) ? { threads } : {} });
        // The workers start in the background.
        await new Promise((resolve) => setTimeout(resolve, 500));
        for (const layer of layers) {
            const columns = [];
            for (const build of Object.values(casesOf(layer, options.batch))) {
                const timed = await time(backend, device, build, options);
                const overhead = await time(backend, device, (ops, v) => v("y", timed.shape), options);
                columns.push((timed.ms - overhead.ms).toFixed(1).padStart(13));
            }
            const label = CPU.has(backend) ? `${backend}, ${threads} thread${threads === 1 ? "" : "s"}` : backend;
            console.log(`${label.padEnd(16)}${nameOf(layer).padEnd(24)}${columns.join("")}`);
        }
        device.destroy();
    }
}
