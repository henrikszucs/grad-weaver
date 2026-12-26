// The products and convolutions of a network's training step one at a time (step-products.mjs), as
// large-products.mjs takes them (GPT-2 small's, ResNet-50's) or from the zoo's networks
// (tests/bench/zoo/networks.mjs: the U-Nets, the transformers), timed by the clock with the GPU
// kept busy: each case repeated for about 40 ms of work a run, its runs back to back until their
// time stops falling (the GPU's clocks have risen) before the timed ones, as PyTorch's loops keep
// it busy. Timed by the device (large-products.mjs), short runs left the RTX 3090 in a slower power
// state on 2026-12-26 (P3, about 800 MHz: every product twice as long as on 2026-12-21, at every
// commit); and after the few seconds a case takes to set up, it climbs back from there over three
// to five seconds of work. So this one reads the SM clock as it times (../shared/gpu-clocks.mjs:
// nvidia-smi, where there is one) and says it per case. Beside PyTorch on CUDA
// (large_products_reference.py, float32 with TF32 off unless --precisions).
//
//   node tests/bench/large/large-products-clock.mjs gpt2 --backends cuda
//   node tests/bench/large/large-products-clock.mjs unet --backends vulkan --cases conv2d
//   --runs 3 (median), --frameworks gradweaver,pytorch, --precisions float32,tf32,bf16 (PyTorch's),
//   --top 20, --cases <text> (only the cases whose description holds it), --json results.json,
//   --precision bfloat16 (ours: the model's compile.precision)
//
// It runs the sources (src/).

import { writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import gw from "../../../src/index.js";
import cuda from "../../../src/backend/cuda/index.js";
import vulkan from "../../../src/backend/vulkan/index.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { sizeOf } from "../../../src/core/graph/shape.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { findPython } from "../../helpers/python.js";
import { sampleClocks } from "../shared/gpu-clocks.mjs";
import { linesOf } from "../shared/references.mjs";
import { casesOf, describe } from "./step-products.mjs";

const BACKENDS = { vulkan, cuda };
// Seconds of a case's runs before the timed ones: at least WARM_UP, then windows of MEASURE until one
// is within SETTLED of the one before (the clocks have stopped rising), WARM_UP_AT_MOST in all; and
// at least those of each timed measurement.
const WARM_UP = 1.5;
const WARM_UP_AT_MOST = 15;
const SETTLED = 0.01;
const MEASURE = 0.5;

function parseOptions(args) {
    const options = { "names": [], "backends": ["vulkan", "cuda"], "frameworks": ["gradweaver", "pytorch"], "precisions": ["float32"], "runs": 3, "top": 20, "cases": null, "json": null, "precision": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (["--backends", "--frameworks", "--precisions"].includes(arg)) {
            options[arg.slice(2)] = args[++index].split(",");
        } else if (arg === "--runs" || arg === "--top") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (["--cases", "--json", "--precision"].includes(arg)) {
            options[arg.slice(2)] = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}`);
        } else {
            options.names.push(arg);
        }
    }
    options.names = options.names.length > 0 ? options.names : ["gpt2"];
    return options;
}

// The case on a device, `repeats` times a run, each repetition on its own copy of the first operand
// (so that none is merged with another and nothing else runs between them): ms per product by the
// clock, the median of `runs` measurements, and the SM clock while it ran.
async function timeCase(device, backend, item, runs, clocks) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const bytes = 4 * (sizeOf(item.operands[0].shape) + sizeOf(item.output));
    // Milliseconds at about 15 TFLOPS: 7.5e9 multiply-adds a millisecond.
    const estimate = item.multiplyAdds / 7.5e9;
    const repeats = Math.max(1, Math.min(40, Math.round(40 / Math.max(estimate, 0.01)), Math.floor(1.5e9 / bytes)));
    const data = [];
    const variable = (name, operand) => {
        const read = graph.addVariable(name, operand.shape, { "dtype": operand.dtype, "trainable": false });
        // Filled by a plain loop: a callback a value took seconds for the vocabulary's operands,
        // in which the GPU fell back to an idle state.
        const values = new Float32Array(sizeOf(operand.shape));
        for (let at = 0; at < values.length; at++) {
            values[at] = ((at * 7919 + name.length) % 1000) / 1000 - 0.5;
        }
        data.push([read.name, values]);
        return ops.read(read);
    };
    const shared = item.operands.map((operand, index) => (index === 0 ? null : variable(`v${index}`, operand)));
    const sums = [];
    for (let repetition = 0; repetition < repeats; repetition++) {
        const inputs = item.operands.map((operand, index) => {
            const value = index === 0 ? variable(`first${repetition}`, operand) : shared[index];
            return operand.permutation === undefined ? value : graph.addNode("transpose", [value], { "axes": operand.permutation })[0];
        });
        const [value] = graph.addNode(item.op, inputs, item.attrs, item.version);
        sums.push(ops.reduceSum(ops.slice(ops.reshape(value, [sizeOf(value.shape)]), 0, 0, 16)));
    }
    const store = new DeviceVariableStore(graph, device);
    data.forEach(([name, values]) => store.place(name, values));
    const executable = new Executable(graph, { "fetches": [sums.reduce((sum, each) => ops.add(sum, each))] }, { backend, device });
    const once = async () => (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
    const during = async (seconds) => {
        const start = performance.now();
        let count = 0;
        while (count < 3 || performance.now() - start < seconds * 1000) {
            await once();
            count++;
        }
        return { "ms": (performance.now() - start) / count / repeats, start, "end": performance.now() };
    };
    try {
        const warm = performance.now();
        await during(WARM_UP);
        let last = await during(MEASURE);
        while (performance.now() - warm < WARM_UP_AT_MOST * 1000) {
            const next = await during(MEASURE);
            const settled = Math.abs(next.ms - last.ms) <= SETTLED * last.ms;
            last = next;
            if (settled) {
                break;
            }
        }
        const measured = [];
        for (let run = 0; run < runs; run++) {
            measured.push(await during(MEASURE));
        }
        const mhz = clocks.clockBetween(measured[0].start, measured.at(-1).end);
        measured.sort((a, b) => a.ms - b.ms);
        return { "ms": measured[Math.floor(runs / 2)].ms, mhz };
    } finally {
        executable.dispose();
        store.dispose();
    }
}

async function timePyTorch(cases, options) {
    const { python, problem } = findPython(["torch"], "pytorch");
    if (!python) {
        return { "error": problem };
    }
    const file = path.join(os.tmpdir(), `gradweaver-products-clock-${process.pid}.json`);
    await writeFile(file, JSON.stringify(cases.map(({ op, attrs, operands, output }) => ({ op, attrs, operands, output }))));
    const { lines, problem: failed } = await linesOf(python, [path.join(import.meta.dirname, "large_products_reference.py"), file, "--precisions", options.precisions.join(","), "--runs", String(Math.max(5, options.runs))]);
    return lines.length === 0 ? { "error": failed } : Object.fromEntries(lines.map(({ precision, ms }) => [precision, ms]));
}

const tflops = (multiplyAdds, ms) => (2 * multiplyAdds / ms / 1e9).toFixed(1);

const options = parseOptions(process.argv.slice(2));
const clocks = sampleClocks();
const results = [];
try {
    for (const name of options.names) {
        const { cases: all, batch } = await casesOf(gw, name, options.precision);
        const cases = options.cases === null ? all : all.filter((item) => describe(item).includes(options.cases));
        const columns = [];
        for (const backend of options.frameworks.includes("gradweaver") ? options.backends : []) {
            if (!(await BACKENDS[backend].isAvailable())) {
                console.log(`"${backend}": not here; passed over.`);
                continue;
            }
            const device = await BACKENDS[backend].createDevice({ "resource": `bench-products-clock-${backend}` });
            const times = [];
            for (const item of cases) {
                times.push(await timeCase(device, backend, item, options.runs, clocks));
            }
            device.destroy();
            columns.push({ "title": `"${backend}"`, "ms": times.map((time) => time.ms), "mhz": times.map((time) => time.mhz) });
        }
        if (options.frameworks.includes("pytorch")) {
            const start = performance.now();
            const torch = await timePyTorch(cases, options);
            // PyTorch's cases run in a process of their own: the SM clock over the whole of it.
            const mhz = clocks.clockBetween(start, performance.now());
            if (torch.error) {
                console.log(`PyTorch: not measured (${torch.error})`);
            } else {
                options.precisions.forEach((precision) => columns.push({ "title": `PyTorch ${precision}`, "ms": torch[precision], "mhz": cases.map(() => mhz) }));
            }
        }
        const total = (ms) => cases.reduce((sum, item, index) => sum + item.count * ms[index], 0);
        const work = cases.reduce((sum, item) => sum + item.count * item.multiplyAdds, 0);
        console.log(`\n${name}, batch ${batch}: ${cases.length} distinct products and convolutions, ${cases.reduce((sum, item) => sum + item.count, 0)} in a training step${options.cases === null ? "" : ` (of ${all.length}, those of "${options.cases}")`}`);
        console.log("  together, ms (TFLOPS):");
        columns.forEach((column) => console.log(`    ${column.title.padEnd(18)} ${total(column.ms).toFixed(1).padStart(8)} (${tflops(work, total(column.ms))})`));
        const order = cases.map((_, index) => index).sort((a, b) => cases[b].count * (columns[0]?.ms[b] ?? 0) - cases[a].count * (columns[0]?.ms[a] ?? 0));
        console.log(`\n  ${"count".padStart(5)}  ${"case".padEnd(56)} ${columns.map((column) => column.title.padStart(16)).join("")}  (ms; TFLOPS; the SM's MHz)`);
        for (const index of order.slice(0, options.top)) {
            const item = cases[index];
            const cell = (column) => `${column.ms[index].toFixed(3)}; ${tflops(item.multiplyAdds, column.ms[index])}`.padStart(16);
            console.log(`  ${String(item.count).padStart(5)}  ${describe(item).padEnd(56)} ${columns.map(cell).join("")}  ${columns.filter((column) => column.mhz).map((column) => column.mhz[index] ?? "?").join(", ")}`);
        }
        results.push({ name, batch, "cases": cases.map((item, index) => ({ "case": describe(item), "count": item.count, "multiplyAdds": item.multiplyAdds, ...Object.fromEntries(columns.map((column) => [column.title, column.ms[index]])), ...Object.fromEntries(columns.filter((column) => column.mhz).map((column) => [`${column.title} MHz`, column.mhz[index]])) })) });
    }
} finally {
    clocks.stop();
}
if (options.json) {
    await writeFile(options.json, JSON.stringify({ "date": new Date().toISOString(), results }, null, 4));
}
