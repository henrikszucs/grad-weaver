// Times attention with dropout: a training pass's attention and its gradient, at the shapes of the
// shakespeare benchmark (workloads.mjs: 64 windows of 64 characters, 4 heads of 16, causal) and
// others, as the attention layers emit it, on "js", "wasm" and "webgpu"
// (docs/plans/done/2026-12-08-solid-backends.md, step 7). Each case runs:
// - "fused":         the attention op and its gradient, without dropout: what a layer without
//                    dropout runs, the bound of what dropout inside the kernels can reach
// - "parts":         with dropout of 0.1, as a layer emitted it before step 7: the weights, a draw
//                    of random numbers, the dropped weights times the values, and the gradient of
//                    those parts
// - "fused dropout": with dropout of 0.1, the attentionDropout op and its gradient
// - "draws":         the draw of random numbers alone, one for each pair of step and position
// The operands are variables kept on the device, of random values, and the step's counter is fed;
// only a sum is read back: a step that sums one operand is measured too, and its time taken off.
//
//   node tests/bench/kernels/attention-dropout.mjs                   every case on "js" and "wasm", on 1 thread and on 8
//   node tests/bench/kernels/attention-dropout.mjs shakespeare       only cases whose name has "shakespeare"
//   node tests/bench/kernels/attention-dropout.mjs --threads 1,4     these numbers of threads (of the CPU backends)
//   node tests/bench/kernels/attention-dropout.mjs --backends webgpu these backends (js, wasm, webgpu; comma-separated)
//   node tests/bench/kernels/attention-dropout.mjs --runs 30         runs per case (default 15), the median
//
// It uses the sources (src/), not the build: it times kernels, which users do not call.

import js from "../../../src/backend/js/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { storeFor } from "../../../src/model/replica.js";
import { allowedPairs, attentionWeights, mixedValues } from "../../../src/ops/definitions/composite/attention.js";

const BACKENDS = { js, wasm, webgpu };
const CPU = new Set(["js", "wasm"]);
const RATE = 0.1;

// Each case: its name, [batch, steps, heads, size], and whether the causal mask hides the future.
const CASES = [
    ["shakespeare", [64, 64, 4, 16], true],
    ["shakespeare, not causal", [64, 64, 4, 16], false],
    ["256 steps", [16, 256, 4, 16], true]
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

// The ways a case runs: what each emits from the variables q, k, v, the gradient g of its result
// and the step's counter.
const WAYS = {
    "fused": (ops, { q, k, v }, causal) => ops.attention(q, k, v, ops.constant(1, [], "bool"), causal),
    "parts": (ops, { q, k, v, step }, causal) => {
        const weights = attentionWeights(ops, q, k, allowedPairs(ops, null, causal, q.shape[1], k.shape[1]));
        const draws = ops.randomUniform(step, weights.shape, 0, "attention:random0");
        const dropped = ops.select(ops.greater(RATE, draws), 0, ops.mul(weights, 1 / (1 - RATE)));
        return mixedValues(ops, dropped, v, q.dtype);
    },
    "fused dropout": (ops, { q, k, v, step }, causal) => ops.attentionDropout(q, k, v, null, step, causal, RATE, 0, "attention:random0"),
    "draws": (ops, { q, step }) => ops.randomUniform(step, [q.shape[0], q.shape[2], q.shape[1], q.shape[1]], 0, "attention:random0")
};

// The median milliseconds of a step that sums what `build` computes from the variables of `shape`
// (and, where `differentiate`, the gradients of q, k and v of the sum of it times g), and the
// kernels of its attention and randomUniform ops.
async function time(backend, device, shape, build, differentiate, runs) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const random = new Random(7, "attention-dropout");
    const [q, k, v, g] = ["q", "k", "v", "g"].map((name) => ops.read(graph.addVariable(name, shape)));
    const step = ops.input("step", [], "uint32");
    const result = build(ops, { q, k, v, g, step });
    const fetched = differentiate
        ? gradients(graph, ops, ops.reduceSum(ops.mul(result, g)), [q, k, v]).map((each) => ops.reduceSum(each)).reduce((a, b) => ops.add(a, b))
        : ops.reduceSum(result);
    const store = storeFor(graph, device);
    for (const name of graph.variables.keys()) {
        await store.set(name, Float32Array.from({ "length": shape.reduce((a, b) => a * b) }, () => random.normal()));
    }
    const executable = new Executable(graph, { "fetches": [fetched] }, { backend, device });
    const kernels = executable.plan().nodes.filter((node) => node.op.startsWith("attention") || node.op === "randomUniform").map((node) => node.kernel);
    try {
        const times = [];
        for (let index = 0; index < runs + 2; index++) {
            const counter = new Tensor([index], [], { "dtype": "uint32" });
            const start = performance.now();
            (await executable.run({ "feeds": { "step": counter }, "variables": store })).forEach((tensor) => tensor.dispose());
            times.push(performance.now() - start);
            counter.dispose();
        }
        // The first two runs prepare the plan, compile and warm the code up.
        const sorted = times.slice(2).sort((a, b) => a - b);
        return { "ms": sorted[Math.floor(sorted.length / 2)], kernels };
    } finally {
        executable.dispose();
        store.dispose?.();
    }
}

const options = parseOptions(process.argv.slice(2));
const cases = CASES.filter(([name]) => options.filter === null || name.includes(options.filter));
console.log(`${options.runs} runs per case, the median, in ms; a step's own cost (a sum of the operands) is taken off; dropout ${RATE}`);
console.log("each: the forward pass, and with its gradient\n");
const columns = ["fused", "parts", "fused dropout"];
console.log(`${"backend".padEnd(16)}${"case".padEnd(26)}${columns.map((name) => name.padStart(18)).join("")}${"draws".padStart(10)}  kernels`);
for (const backend of options.backends) {
    if (!(await BACKENDS[backend].isAvailable())) {
        console.log(`${backend.padEnd(16)}not available here`);
        continue;
    }
    for (const threads of CPU.has(backend) ? options.threads : [1]) {
        const resource = `attention-dropout-${backend}-${threads}`;
        const device = await BACKENDS[backend].createDevice({ resource, ...(CPU.has(backend) ? { "options": { threads } } : {}) });
        // The workers start in the background.
        await new Promise((resolve) => setTimeout(resolve, 500));
        for (const [name, shape, causal] of cases) {
            const overhead = (await time(backend, device, shape, (ops, { q }) => q, false, options.runs)).ms;
            const ms = (result) => (result.ms - overhead).toFixed(1);
            const kernels = new Set();
            const cells = [];
            for (const way of columns) {
                const forward = await time(backend, device, shape, (ops, operands) => WAYS[way](ops, operands, causal), false, options.runs);
                const both = await time(backend, device, shape, (ops, operands) => WAYS[way](ops, operands, causal), true, options.runs);
                [forward, both].forEach((result) => result.kernels.forEach((kernel) => kernels.add(kernel)));
                cells.push(`${ms(forward)}, ${ms(both)}`.padStart(18));
            }
            const draws = ms(await time(backend, device, shape, WAYS.draws, false, options.runs)).padStart(10);
            const label = CPU.has(backend) ? `${backend}, ${threads} thread${threads === 1 ? "" : "s"}` : backend;
            console.log(`${label.padEnd(16)}${name.padEnd(26)}${cells.join("")}${draws}  ${[...kernels].join(", ")}`);
        }
        device.destroy();
    }
}
process.exit(0);
