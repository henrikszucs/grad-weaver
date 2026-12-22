// The products and convolutions of the large networks' training steps, one at a time, on "vulkan"
// and "cuda" beside PyTorch's (step 1 of docs/plans/done/2026-12-16-faster-than-pytorch.md): every
// product and convolution of the step of large-networks.mjs, taken from the model's graph with its
// shapes and settings (a transposed operand as the graph has it), each distinct one compiled alone,
// repeated for about 40 ms of work so that the GPU keeps its clocks, and timed by the device (the
// GPU time of its dispatches, transposes included), and the same in
// PyTorch on CUDA (large_products_reference.py): torch.matmul, F.conv2d and its two gradients
// (channels last and first, the faster), in float32 (TF32 off), TF32 and bfloat16. Each case's
// TFLOPS, and the step's products and convolutions together, each case times its count in it.
//
//   node tests/bench/large/large-products.mjs                       both networks, "vulkan" and "cuda"
//   node tests/bench/large/large-products.mjs gpt2 --backends vulkan
//   --runs 10 (median), --frameworks gradweaver,pytorch, --precisions float32,tf32,bf16 (PyTorch's),
//   --top 20 (cases listed, the longest first), --json results.json, --precision bfloat16 (ours: the
//   model's compile.precision, whose products and convolutions are then of that dtype; default none)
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
import { resolveShape, sizeOf } from "../../../src/core/graph/shape.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { findPython } from "../../helpers/python.js";
import { NETWORKS } from "./large-networks.mjs";
import { linesOf } from "../shared/references.mjs";

const BACKENDS = { vulkan, cuda };

function parseOptions(args) {
    const options = { "names": [], "backends": ["vulkan", "cuda"], "frameworks": ["gradweaver", "pytorch"], "precisions": ["float32", "tf32", "bf16"], "runs": 10, "top": 20, "json": null, "precision": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (["--backends", "--frameworks", "--precisions"].includes(arg)) {
            options[arg.slice(2)] = args[++index].split(",");
        } else if (arg === "--runs" || arg === "--top") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--precision") {
            options.precision = args[++index];
        } else if (arg === "--json") {
            options.json = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (NETWORKS[arg]) {
            options.names.push(arg);
        } else {
            throw new Error(`There is no network "${arg}": ${Object.keys(NETWORKS).join(", ")}.`);
        }
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

const COMPUTES = /^(matmul|dense|conv)/;

// An operand of a case: its stored shape, and the permutation of the transpose the graph reads it
// through (null for none).
function operandOf(input, batch) {
    const transposed = input.node.op === "transpose";
    const source = transposed ? input.node.inputs[0] : input;
    return { "shape": resolveShape(source.shape, batch), "permutation": transposed ? input.node.attrs.axes ?? null : undefined, "dtype": source.dtype };
}

// The distinct products and convolutions of a network's training step, with how often each runs
// and its multiply-adds: [{ op, attrs, version, operands, output, count, multiplyAdds }].
async function casesOf(name, precision) {
    const network = NETWORKS[name];
    const resource = await gw.backend.addResource({ "backend": "js" });
    const model = await network.create(resource, precision === null ? undefined : { precision });
    try {
        const { built } = model[INTERNALS]();
        const cases = new Map();
        for (const node of neededNodes(built.train.fetches, built.train.assigns)) {
            if (!COMPUTES.test(node.op)) {
                continue;
            }
            const operands = node.inputs.map((input) => operandOf(input, network.batch));
            const output = resolveShape(node.outputs[0].shape, network.batch);
            const key = JSON.stringify([node.op, operands, node.attrs]);
            const found = cases.get(key) ?? { "op": node.op, "attrs": node.attrs, "version": node.version, operands, output, "count": 0, "multiplyAdds": multiplyAddsOf(node.op, node.inputs.map((input) => resolveShape(input.shape, network.batch)), output) };
            found.count++;
            cases.set(key, found);
        }
        return [...cases.values()];
    } finally {
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
}

// The multiply-adds of a product or convolution, from the shapes of its inputs (as it reads them)
// and its output.
function multiplyAddsOf(op, shapes, output) {
    if (op.startsWith("matmul") || op === "dense") {
        return sizeOf(output) * shapes[0].at(-1);
    }
    // Each output position of the forward convolution meets the kernel of its channel once: that
    // is the output of conv2d, the first input (the output's gradient) of conv2dTranspose, the
    // second of a kernel gradient, whose result is the kernel.
    if (op.endsWith("KernelGradient")) {
        return sizeOf(shapes[1]) * sizeOf(output) / output.at(-1);
    }
    return sizeOf(op.includes("Transpose") ? shapes[0] : output) * sizeOf(shapes[1]) / shapes[1].at(-1);
}

// The case on a device, `repeats` times in one run, so that the GPU works without a pause as in
// a training step (between short runs it falls to a slower power state, and the same kernel takes
// up to twice as long): the GPU time of its dispatches (transposes included) per repetition, in
// ms, the median of `runs`; and the kernels that ran it. Each repetition scales the first operand
// by a constant of its own (a separate kernel, not counted), so that none is merged with another.
async function timeRepeated(device, backend, item, runs, repeats) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const data = [];
    const reads = item.operands.map((operand, index) => {
        const variable = graph.addVariable(`v${index}`, operand.shape, { "dtype": operand.dtype, "trainable": false });
        data.push([variable.name, Float32Array.from({ "length": sizeOf(operand.shape) }, (_, at) => ((at * 7919) % 1000) / 1000 - 0.5)]);
        return ops.read(variable);
    });
    const sums = [];
    for (let repetition = 0; repetition < repeats; repetition++) {
        const inputs = item.operands.map((operand, index) => {
            // Each repetition's first operand scaled apart, so that none is merged with another: by
            // 1 + r / 1024 in float32, by 1 + r / 64 in 16 bits, where the first rounds to 1.
            const value = index === 0 && repeats > 1 ? ops.mul(reads[0], ops.constant(1 + repetition / (operand.dtype === "float32" ? 1024 : 64), [], operand.dtype)) : reads[index];
            return operand.permutation === undefined ? value : graph.addNode("transpose", [value], { "axes": operand.permutation })[0];
        });
        const [value] = graph.addNode(item.op, inputs, item.attrs, item.version);
        sums.push(ops.reduceSum(ops.slice(ops.reshape(value, [sizeOf(value.shape)]), 0, 0, 16)));
    }
    const step = { "fetches": [sums.reduce((sum, each) => ops.add(sum, each))] };
    const store = new DeviceVariableStore(graph, device);
    data.forEach(([name, values]) => store.place(name, values));
    const executable = new Executable(graph, step, { backend, device });
    const dispatches = [];
    const counted = () => dispatches.filter(({ label }) => COMPUTES.test(label.op) || label.op === "transpose");
    try {
        device.timing = { "record": (label, ms) => dispatches.push({ label, ms }) };
        const once = async () => (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
        // Half a second at least first, so that the GPU keeps or reaches its clocks.
        for (let index = 0, start = performance.now(); index < 3 || performance.now() - start < 500; index++) {
            await once();
        }
        const times = [];
        for (let index = 0; index < runs; index++) {
            dispatches.length = 0;
            await once();
            times.push(counted().reduce((sum, { ms }) => sum + ms, 0) / repeats);
        }
        times.sort((a, b) => a - b);
        return { "ms": times[Math.floor(runs / 2)], "kernels": [...new Set(counted().map(({ label }) => label.kernel))] };
    } finally {
        device.timing = null;
        executable.dispose();
        store.dispose();
    }
}

// The case as timeRepeated() times it, repeated for about 40 ms of work a run (at most 40 times,
// and within 1.5 GB of copies of the first operand and of results), from a first estimate.
async function timeCase(device, backend, item, runs) {
    const estimate = await timeRepeated(device, backend, item, 2, 1);
    const bytes = 4 * (sizeOf(item.operands[0].shape) + sizeOf(item.output));
    const repeats = Math.max(1, Math.min(40, Math.round(40 / Math.max(estimate.ms, 0.01)), Math.floor(1.5e9 / bytes)));
    return repeats === 1 ? estimate : timeRepeated(device, backend, item, runs, repeats);
}

// PyTorch's times of the cases: { [precision]: [ms per case] }, or { error }.
async function timePyTorch(cases, options) {
    const { python, problem } = findPython(["torch"], "pytorch");
    if (!python) {
        return { "error": problem };
    }
    const file = path.join(os.tmpdir(), `gradweaver-products-${process.pid}.json`);
    await writeFile(file, JSON.stringify(cases.map(({ op, attrs, operands, output }) => ({ op, attrs, operands, output }))));
    const { lines, problem: failed } = await linesOf(python, [path.join(import.meta.dirname, "large_products_reference.py"), file, "--precisions", options.precisions.join(","), "--runs", String(options.runs)]);
    if (lines.length === 0) {
        return { "error": failed };
    }
    return Object.fromEntries(lines.map(({ precision, ms }) => [precision, ms]));
}

const describe = ({ op, operands, attrs }) => `${op} ${operands.map(({ shape, permutation }) => `${permutation === undefined ? "" : "T"}[${shape.join(", ")}]`).join(" ")}${attrs.strides ? ` /${attrs.strides[0]}` : ""}`;
const tflops = (multiplyAdds, ms) => (2 * multiplyAdds / ms / 1e9).toFixed(1);

const options = parseOptions(process.argv.slice(2));
const results = [];
for (const name of options.names) {
    const cases = await casesOf(name, options.precision);
    const columns = [];
    if (options.frameworks.includes("gradweaver")) {
        for (const backend of options.backends) {
            if (!(await BACKENDS[backend].isAvailable())) {
                console.log(`"${backend}": not here; passed over.`);
                continue;
            }
            const device = await BACKENDS[backend].createDevice({ "resource": `bench-products-${backend}` });
            const times = [];
            for (const item of cases) {
                times.push(await timeCase(device, backend, item, options.runs));
            }
            device.destroy();
            columns.push({ "title": `"${backend}"`, "ms": times.map((time) => time.ms), "kernels": times.map((time) => time.kernels) });
        }
    }
    if (options.frameworks.includes("pytorch")) {
        const torch = await timePyTorch(cases, options);
        if (torch.error) {
            console.log(`PyTorch: not measured (${torch.error})`);
        } else {
            options.precisions.forEach((precision) => columns.push({ "title": `PyTorch ${precision}`, "ms": torch[precision] }));
        }
    }
    const total = (ms) => cases.reduce((sum, item, index) => sum + item.count * ms[index], 0);
    const work = cases.reduce((sum, item) => sum + item.count * item.multiplyAdds, 0);
    console.log(`\n${name}, batch ${NETWORKS[name].batch}: ${cases.length} distinct products and convolutions, ${cases.reduce((sum, item) => sum + item.count, 0)} in a training step`);
    console.log("  the step's products and convolutions together, ms (TFLOPS):");
    columns.forEach((column) => console.log(`    ${column.title.padEnd(18)} ${total(column.ms).toFixed(1).padStart(8)} (${tflops(work, total(column.ms))})`));
    const order = cases.map((_, index) => index).sort((a, b) => cases[b].count * (columns[0]?.ms[b] ?? 0) - cases[a].count * (columns[0]?.ms[a] ?? 0));
    console.log(`\n  ${"count".padStart(5)}  ${"case".padEnd(52)} ${columns.map((column) => column.title.padStart(16)).join("")}  (ms; TFLOPS)`);
    for (const index of order.slice(0, options.top)) {
        const item = cases[index];
        console.log(`  ${String(item.count).padStart(5)}  ${describe(item).padEnd(52)} ${columns.map((column) => `${column.ms[index].toFixed(3)}; ${tflops(item.multiplyAdds, column.ms[index])}`.padStart(16)).join("")}  ${columns[0]?.kernels?.[index]?.join(", ") ?? ""}`);
    }
    results.push({ name, "cases": cases.map((item, index) => ({ "case": describe(item), "count": item.count, "multiplyAdds": item.multiplyAdds, ...Object.fromEntries(columns.map((column) => [column.title, column.ms[index]])) })) });
}
if (options.json) {
    await writeFile(options.json, JSON.stringify({ "date": new Date().toISOString(), results }, null, 4));
}
