// Times maxPool and avgPool, which are composite: each spatial axis cut into windows by slices and
// reshapes (copies of the input where windows overlap or the input is padded), then reduceMax or
// reduceMean (docs/plans/2026-12-07-ops-and-layers.md, step 7). Each alone, and with its gradient
// (the backward pass through the windows: reduceMaxGrad or a division, then the slices' pads
// added). Beside them, a direct loop of max pooling in plain JavaScript on one thread, of the kind
// a kernel of the op's own would start from: what the windows' copies cost, and whether a kernel
// would pay. The operands are variables kept on the device, of random values; only a sum is read
// back: for each case, a step that sums a variable of the shape of its result is measured too,
// and its time taken off.
//
//   node tests/bench/kernels/pooling.mjs                       every layer, on "js" and "wasm", 1 thread and 8
//   node tests/bench/kernels/pooling.mjs 112x112               only layers whose name has "112x112"
//   node tests/bench/kernels/pooling.mjs --threads 1,4         these numbers of threads
//   node tests/bench/kernels/pooling.mjs --backends webgpu     these backends (js, wasm, webgpu; comma-separated)
//   node tests/bench/kernels/pooling.mjs --batch 4             inputs per step (default 2)
//   node tests/bench/kernels/pooling.mjs --runs 9              runs per case (default 5), the median
//   node tests/bench/kernels/pooling.mjs --no-direct           without the direct loop
//
// It uses the sources (src/), not the build: it times ops, which users do not call.

import js from "../../../src/backend/js/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { storeFor } from "../../../src/model/replica.js";

const BACKENDS = { js, wasm, webgpu };
const CPU = new Set(["js", "wasm"]);

// Pooling layers of common networks: [sizes, channels, window, stride, padding]. ResNet's first
// (3 x 3, 2 apart, "same"), VGG's (2 x 2 that tile: one reshape), Inception's (3 x 3 one apart),
// a sequence's, and C3D's (2 x 2 x 2 that tile, and 3 x 3 x 3 2 apart).
const LAYERS = [
    [[112, 112], 64, 3, 2, "same"],
    [[56, 56], 128, 2, 2, "valid"],
    [[28, 28], 256, 3, 1, "same"],
    [[1024], 64, 3, 2, "same"],
    [[16, 56, 56], 32, 2, 2, "valid"],
    [[8, 28, 28], 64, 3, 2, "same"]
];

const nameOf = ([sizes, channels, window, stride, padding]) => `${sizes.join("x")}x${channels} ${window}/${stride} ${padding}`;

// Each case of a layer: the value it computes in `graph` from variables made by `v(name, shape)`.
function casesOf([sizes, channels, window, stride, padding], batch) {
    const shape = [batch, ...sizes, channels];
    const windows = sizes.map(() => window);
    const strides = sizes.map(() => stride);
    // The gradient with respect to x of the sum of the result times a variable of its shape.
    const withGradient = (op) => (ops, v, graph) => {
        const x = v("x", shape);
        const pooled = ops[op](x, windows, strides, padding);
        return gradients(graph, ops, ops.reduceSum(ops.mul(pooled, v("g", pooled.shape))), [x])[0];
    };
    return {
        "max": (ops, v) => ops.maxPool(v("x", shape), windows, strides, padding),
        "max + grad": withGradient("maxPool"),
        "avg": (ops, v) => ops.avgPool(v("x", shape), windows, strides, padding),
        "avg + grad": withGradient("avgPool")
    };
}

/**
 * Max pooling done directly, in any number of spatial axes (seen as three, the first ones of
 * size 1): for each result position, the largest of its window's positions inside x, channel by
 * channel (contiguous). On the calling thread.
 */
function direct([sizes, channels, window, stride, padding], batch, x) {
    const [depth, height, width] = [...new Array(3 - sizes.length).fill(1), ...sizes];
    const along = (size, own) => {
        if (!own) {
            return { "out": 1, "before": 0, "span": 1 };
        }
        const out = padding === "same" ? Math.ceil(size / stride) : Math.floor((size - window) / stride) + 1;
        const before = padding === "same" ? Math.floor(Math.max((out - 1) * stride + window - size, 0) / 2) : 0;
        return { out, before, "span": window };
    };
    const [d, h, w] = [depth, height, width].map((size, axis) => along(size, axis >= 3 - sizes.length));
    const steps = [d, h, w].map(({ span }) => (span === 1 ? 1 : stride));
    const result = new Float32Array(batch * d.out * h.out * w.out * channels);
    const largest = new Float64Array(channels);
    let at = 0;
    for (let b = 0; b < batch; b++) {
        for (let od = 0; od < d.out; od++) {
            for (let oh = 0; oh < h.out; oh++) {
                for (let ow = 0; ow < w.out; ow++) {
                    largest.fill(-Infinity);
                    for (let id = od * steps[0] - d.before; id < od * steps[0] - d.before + d.span; id++) {
                        for (let ih = oh * steps[1] - h.before; ih < oh * steps[1] - h.before + h.span; ih++) {
                            for (let iw = ow * steps[2] - w.before; iw < ow * steps[2] - w.before + w.span; iw++) {
                                if (id < 0 || id >= depth || ih < 0 || ih >= height || iw < 0 || iw >= width) {
                                    continue;
                                }
                                const input = (((b * depth + id) * height + ih) * width + iw) * channels;
                                for (let c = 0; c < channels; c++) {
                                    largest[c] = Math.max(largest[c], x[input + c]);
                                }
                            }
                        }
                    }
                    for (let c = 0; c < channels; c++) {
                        result[at++] = largest[c];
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
    const value = build(ops, variable, graph);
    const step = { "fetches": [ops.reduceSum(value)] };
    const store = storeFor(graph, device);
    const random = new Random(7, "pooling");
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
const CASES = ["max", "max + grad", "avg", "avg + grad"];
console.log(`batch ${options.batch}; ${options.runs} runs per case, the median; a step's own cost (a sum of a value of the result's shape) is taken off\n`);
console.log(`${"".padEnd(16)}${"layer".padEnd(26)}${CASES.map((name) => name.padStart(12)).join("")}`);
if (options.direct) {
    const random = new Random(8, "pooling direct");
    for (const layer of layers) {
        const [sizes, channels] = layer;
        const x = Float32Array.from({ "length": options.batch * sizes.reduce((a, b) => a * b) * channels }, () => random.normal());
        const times = [];
        for (let index = 0; index < options.runs + 1; index++) {
            const start = performance.now();
            direct(layer, options.batch, x);
            times.push(performance.now() - start);
        }
        console.log(`${"direct loop".padEnd(16)}${nameOf(layer).padEnd(26)}${median(times.slice(1)).toFixed(1).padStart(12)}`);
    }
}
for (const backend of options.backends) {
    if (!(await BACKENDS[backend].isAvailable())) {
        console.log(`${backend.padEnd(16)}not available here`);
        continue;
    }
    for (const threads of CPU.has(backend) ? options.threads : [1]) {
        const device = await BACKENDS[backend].createDevice({ "resource": `pooling-${backend}-${threads}`, "options": CPU.has(backend) ? { threads } : {} });
        // The workers start in the background.
        await new Promise((resolve) => setTimeout(resolve, 500));
        for (const layer of layers) {
            const columns = [];
            for (const build of Object.values(casesOf(layer, options.batch))) {
                const timed = await time(backend, device, build, options);
                const overhead = await time(backend, device, (ops, v) => v("y", timed.shape), options);
                columns.push((timed.ms - overhead.ms).toFixed(1).padStart(12));
            }
            const label = CPU.has(backend) ? `${backend}, ${threads} thread${threads === 1 ? "" : "s"}` : backend;
            console.log(`${label.padEnd(16)}${nameOf(layer).padEnd(26)}${columns.join("")}`);
        }
        device.destroy();
    }
}
