// Times the CPU backends' attention kernels: attention, and attention with its gradient, at the
// shapes of the shakespeare benchmark (workloads.mjs: 64 windows of 64 characters, 4 heads of 16,
// causal), without the causal mask, at a longer sequence and with wider heads, on "js" and "wasm",
// so that a faster loop shows what it gains (docs/plans/2026-12-06-cpu-attention.md).
// The operands are variables kept on the device, of random values; only a sum is read back: a
// step that sums one operand is measured too, and its time taken off.
//
//   node tests/bench/kernels/cpu-attention.mjs                   every case, on 1 thread and on 8
//   node tests/bench/kernels/cpu-attention.mjs shakespeare       only cases whose name has "shakespeare"
//   node tests/bench/kernels/cpu-attention.mjs --threads 1,4     these numbers of threads
//   node tests/bench/kernels/cpu-attention.mjs --backends js     these backends (comma-separated)
//   node tests/bench/kernels/cpu-attention.mjs --runs 30         runs per case (default 15), the median
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

import js from "../../../src/backend/js/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { storeFor } from "../../../src/model/replica.js";

const BACKENDS = { js, wasm };

// Each case: its name, [batch, steps, heads, size], and whether the causal mask hides the future.
const CASES = [
    ["shakespeare", [64, 64, 4, 16], true],
    ["shakespeare, not causal", [64, 64, 4, 16], false],
    ["256 steps", [16, 256, 4, 16], true],
    ["heads of 32", [64, 64, 2, 32], true]
];

function parseOptions(args) {
    const options = { "filter": null, "runs": 15, "threads": [1, 8], "backends": ["js", "wasm"] };
    for (let index = 0; index < args.length; index++) {
        if (args[index] === "--runs") {
            options.runs = Number(args[++index]);
        } else if (args[index] === "--threads") {
            options.threads = (args[++index] ?? "").split(",").map(Number);
        } else if (args[index] === "--backends") {
            options.backends = (args[++index] ?? "").split(",");
        } else {
            options.filter = args[index];
        }
    }
    return options;
}

// The median milliseconds of a step that sums what `build` computes from the variables q, k, v
// and g of `shape`, and the kernels of its attention ops.
function time(backend, device, shape, build, runs) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const random = new Random(7, "cpu-attention");
    const [q, k, v, g] = ["q", "k", "v", "g"].map((name) => ops.read(graph.addVariable(name, shape)));
    const step = { "fetches": [ops.reduceSum(build(ops, q, k, v, g))] };
    const store = storeFor(graph, device);
    for (const name of graph.variables.keys()) {
        store.set(name, Float32Array.from({ "length": shape.reduce((a, b) => a * b) }, () => random.normal()));
    }
    const executable = new Executable(graph, step, { backend, device });
    const kernels = executable.plan().nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel);
    try {
        const times = [];
        for (let index = 0; index < runs + 2; index++) {
            const start = performance.now();
            executable.run({ "feeds": {}, "variables": store }).forEach((tensor) => tensor.dispose());
            times.push(performance.now() - start);
        }
        // The first two runs prepare the plan and warm the code up.
        const sorted = times.slice(2).sort((a, b) => a - b);
        return { "ms": sorted[Math.floor(sorted.length / 2)], kernels };
    } finally {
        executable.dispose();
        store.dispose?.();
    }
}

const options = parseOptions(process.argv.slice(2));
const cases = CASES.filter(([name]) => options.filter === null || name.includes(options.filter));
console.log(`${options.runs} runs per case, the median; a step's own cost (a sum of the operands) is taken off\n`);
console.log(`${"backend".padEnd(16)}${"case".padEnd(26)}${"attention".padStart(12)}${"with gradient".padStart(16)}  kernels`);
for (const threads of options.threads) {
    for (const backend of options.backends) {
        const device = await BACKENDS[backend].createDevice({ "resource": `cpu-attention-${backend}-${threads}`, "options": { threads } });
        // The workers start in the background.
        await new Promise((resolve) => setTimeout(resolve, 500));
        for (const [name, shape, causal] of cases) {
            const mask = (ops) => ops.constant(1, [], "bool");
            const overhead = time(backend, device, shape, (ops, q) => q, options.runs).ms;
            const forward = time(backend, device, shape, (ops, q, k, v) => ops.attention(q, k, v, mask(ops), causal), options.runs);
            const both = time(backend, device, shape, (ops, q, k, v, g) => {
                const output = ops.attention(q, k, v, mask(ops), causal);
                return ops.attentionGrad(q, k, v, mask(ops), output, g, causal);
            }, options.runs);
            const label = `${backend}, ${threads} thread${threads === 1 ? "" : "s"}`;
            const ms = (value) => (value - overhead).toFixed(2).padStart(12);
            const idle = threads > 1 && device.pool.workerChunks === 0 ? " (the workers took no part)" : "";
            console.log(`${label.padEnd(16)}${name.padEnd(26)}${ms(forward.ms)}${ms(both.ms).padStart(16)}  ${[...new Set([...forward.kernels, ...both.kernels])].join(", ")}${idle}`);
        }
        device.destroy();
    }
}
