// Times depthwise convolutions (conv2d with as many groups as channels, a 3 x 3 kernel, "same"),
// their input gradient (conv2dTranspose) and their kernel gradient (conv2dKernelGradient), at the
// sizes of MobileNet's depthwise layers (224 x 224 images, width 1), on the CPU backends and on
// WebGPU where there is an adapter; and beside each, the pointwise 1 x 1 convolution that follows
// it in a MobileNet block (to twice the channels), which does 2 · channels / 9 times the
// multiply-adds: a depthwise convolution that takes about as long as it is too slow
// (docs/plans/2026-12-07-ops-and-layers.md, step 5).
// The operands are variables kept on the device, of random values; only a sum is read back: for
// each case, a step that sums a variable of the shape of its result is measured too, and its time
// taken off.
//
//   node tests/bench/kernels/depthwise.mjs                        every layer, on "js" and "wasm", 1 thread and 8
//   node tests/bench/kernels/depthwise.mjs 56x56                  only layers whose name has "56x56"
//   node tests/bench/kernels/depthwise.mjs --threads 1,4          these numbers of threads
//   node tests/bench/kernels/depthwise.mjs --backends webgpu      these backends (js, wasm, webgpu; comma-separated)
//   node tests/bench/kernels/depthwise.mjs --batch 32             images per step (default 8)
//   node tests/bench/kernels/depthwise.mjs --runs 30              runs per case (default 9), the median
//   node tests/bench/kernels/depthwise.mjs --kernels conv2d=webgpu.conv2d.direct   forces kernels (op=kernel)
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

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

// MobileNet's depthwise layers: [height, width, channels, stride].
const LAYERS = [[112, 112, 32, 1], [112, 112, 64, 2], [56, 56, 128, 1], [28, 28, 256, 1], [14, 14, 512, 1], [7, 7, 1024, 1]];

// Each case of a layer: its name, and the value it computes from variables made by `v(name, shape)`.
function casesOf([height, width, channels, stride], batch) {
    const image = [batch, height, width, channels];
    const out = [batch, Math.ceil(height / stride), Math.ceil(width / stride), channels];
    const strides = [stride, stride];
    return [
        ["depthwise", (ops, v) => ops.conv2d(v("x", image), v("k", [3, 3, 1, channels]), strides, "same", [1, 1], channels)],
        ["transpose", (ops, v) => ops.conv2dTranspose(v("g", out), v("k", [3, 3, 1, channels]), [height, width], strides, "same", [1, 1], channels)],
        ["kernel gradient", (ops, v) => ops.conv2dKernelGradient(v("x", image), v("g", out), [3, 3], strides, "same", [1, 1], channels)],
        ["pointwise", (ops, v) => ops.conv2d(v("x", out), v("k", [1, 1, channels, 2 * channels]), [1, 1], "valid")]
    ];
}

function parseOptions(args) {
    const options = { "filter": null, "runs": 9, "threads": [1, 8], "backends": ["js", "wasm"], "batch": 8, "kernels": {} };
    for (let index = 0; index < args.length; index++) {
        if (args[index] === "--runs") {
            options.runs = Number(args[++index]);
        } else if (args[index] === "--threads") {
            options.threads = (args[++index] ?? "").split(",").map(Number);
        } else if (args[index] === "--backends") {
            options.backends = (args[++index] ?? "").split(",");
        } else if (args[index] === "--batch") {
            options.batch = Number(args[++index]);
        } else if (args[index] === "--kernels") {
            options.kernels = Object.fromEntries((args[++index] ?? "").split(",").map((pair) => pair.split("=")));
        } else {
            options.filter = args[index];
        }
    }
    return options;
}

// The median milliseconds of a step that sums what `build` computes, the kernels of its
// convolutions, and the shape of what it sums.
async function time(backend, device, build, { runs, kernels }) {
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
    const random = new Random(7, "depthwise");
    for (const [name, shape] of shapes) {
        await store.set(name, Float32Array.from({ "length": shape.reduce((a, b) => a * b) }, () => random.normal()));
    }
    const executable = new Executable(graph, step, { backend, device, kernels });
    const used = executable.plan().nodes.filter((node) => node.op.startsWith("conv2d")).map((node) => node.kernel);
    try {
        const times = [];
        for (let index = 0; index < runs + 2; index++) {
            const start = performance.now();
            (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
            times.push(performance.now() - start);
        }
        // The first two runs prepare the plan, compile and warm the code up.
        const sorted = times.slice(2).sort((a, b) => a - b);
        return { "ms": sorted[Math.floor(sorted.length / 2)], "kernels": used, "shape": value.shape };
    } finally {
        executable.dispose();
        store.dispose?.();
    }
}

const options = parseOptions(process.argv.slice(2));
const layers = LAYERS.filter(([height, width, channels, stride]) => options.filter === null || `${height}x${width}x${channels}/${stride}`.includes(options.filter));
console.log(`batch ${options.batch}, 3 x 3 kernels, "same"; ${options.runs} runs per case, the median; a step's own cost (a sum of a value of the result's shape) is taken off\n`);
console.log(`${"backend".padEnd(16)}${"layer".padEnd(18)}${"depthwise".padStart(11)}${"transpose".padStart(11)}${"kernel grad".padStart(13)}${"pointwise".padStart(11)}  kernels`);
for (const backend of options.backends) {
    if (!(await BACKENDS[backend].isAvailable())) {
        console.log(`${backend.padEnd(16)}not available here`);
        continue;
    }
    for (const threads of CPU.has(backend) ? options.threads : [1]) {
        const device = await BACKENDS[backend].createDevice({ "resource": `depthwise-${backend}-${threads}`, "options": CPU.has(backend) ? { threads } : {} });
        // The workers start in the background.
        await new Promise((resolve) => setTimeout(resolve, 500));
        for (const layer of layers) {
            const [height, width, channels, stride] = layer;
            const results = [];
            for (const [, build] of casesOf(layer, options.batch)) {
                const timed = await time(backend, device, build, options);
                const overhead = await time(backend, device, (ops, v) => v("y", timed.shape), options);
                results.push({ ...timed, "ms": timed.ms - overhead.ms });
            }
            const label = CPU.has(backend) ? `${backend}, ${threads} thread${threads === 1 ? "" : "s"}` : backend;
            const widths = [11, 11, 13, 11];
            const columns = results.map(({ ms }, index) => ms.toFixed(2).padStart(widths[index])).join("");
            const used = [...new Set(results.flatMap(({ kernels }) => kernels))].join(", ");
            console.log(`${label.padEnd(16)}${`${height}x${width}x${channels}/${stride}`.padEnd(18)}${columns}  ${used}`);
        }
        device.destroy();
    }
}
