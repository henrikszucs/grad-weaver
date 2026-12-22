// Square matrix products on "vulkan" and "cuda", in bfloat16, float16 and float32, beside
// torch.matmul's (step 4 of docs/plans/done/2026-12-16-faster-than-pytorch.md): matmul of two n x n
// matrices held on the device, repeated for about 40 ms of work so that the GPU keeps its clocks,
// each repetition's first operand scaled by a constant of its own (1 + r/64, exact in 16 bits, so
// that no two are merged; its kernel not counted), and timed by the device (the GPU time of the
// products' dispatches), the median of `runs`; with the kernel that ran it. PyTorch's through
// large_products_reference.py, in float32 (TF32 off), TF32 and bfloat16 (float32 sums).
//
//   node tests/bench/large/matrix-products.mjs                        sizes 1024, 2048, 4096, 8192
//   --sizes 4096, --dtypes bfloat16,float16,float32, --backends vulkan,cuda, --runs 10,
//   --frameworks gradweaver,pytorch, --precisions float32,tf32,bf16 (PyTorch's)
//
// It runs the sources (src/).

import { writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import "../../../src/index.js";
import cuda from "../../../src/backend/cuda/index.js";
import vulkan from "../../../src/backend/vulkan/index.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { findPython } from "../../helpers/python.js";
import { linesOf } from "../shared/references.mjs";

const BACKENDS = { vulkan, cuda };

function parseOptions(args) {
    const options = { "sizes": [1024, 2048, 4096, 8192], "dtypes": ["bfloat16", "float16", "float32"], "backends": ["vulkan", "cuda"], "frameworks": ["gradweaver", "pytorch"], "precisions": ["float32", "tf32", "bf16"], "runs": 10 };
    for (let index = 0; index < args.length; index++) {
        const [name, value] = [args[index].replace(/^--/, ""), args[index + 1]];
        if (!Object.hasOwn(options, name) || value === undefined) {
            throw new Error(`Unknown option ${args[index]}: see the comment at the top of this file.`);
        }
        options[name] = name === "runs" ? Number(value) : value.split(",").map((each) => (name === "sizes" ? Number(each) : each));
        index++;
    }
    return options;
}

// matmul of n x n `dtype` matrices, `repeats` times a run, on a device: its GPU time per product
// in ms (the median of `runs`), and the kernels that ran it.
async function timeRepeated(device, backend, n, dtype, runs, repeats) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const [a, b] = ["a", "b"].map((name) => graph.addVariable(name, [n, n], { dtype, "trainable": false }));
    const sums = [];
    for (let repetition = 0; repetition < repeats; repetition++) {
        const first = repeats > 1 ? ops.mul(ops.read(a), ops.constant(1 + repetition / 64, [], dtype)) : ops.read(a);
        const product = ops.matmul(first, ops.read(b));
        sums.push(ops.reduceSum(ops.slice(ops.reshape(product, [n * n]), 0, 0, 16)));
    }
    const step = { "fetches": [sums.reduce((sum, each) => ops.add(sum, each))] };
    const store = new DeviceVariableStore(graph, device);
    const values = Float32Array.from({ "length": n * n }, (_, at) => ((at * 7919) % 1000) / 1000 - 0.5);
    // float16 variables are held in their own arrays; bfloat16 ones have float32 masters.
    ["a", "b"].forEach((name) => store.place(name, dtype === "float16" ? Float16Array.from(values) : values));
    const executable = new Executable(graph, step, { backend, device });
    const dispatches = [];
    const products = () => dispatches.filter(({ label }) => label.op === "matmul");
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
            times.push(products().reduce((sum, { ms }) => sum + ms, 0) / repeats);
        }
        times.sort((x, y) => x - y);
        return { "ms": times[Math.floor(runs / 2)], "kernels": [...new Set(products().map(({ label }) => label.kernel))] };
    } finally {
        device.timing = null;
        executable.dispose();
        store.dispose();
    }
}

// As timeRepeated(), repeated for about 40 ms of work a run (at most 40 times), from an estimate.
async function timeCase(device, backend, n, dtype, runs) {
    const estimate = await timeRepeated(device, backend, n, dtype, 2, 1);
    const repeats = Math.max(1, Math.min(40, Math.round(40 / Math.max(estimate.ms, 0.01))));
    return repeats === 1 ? estimate : timeRepeated(device, backend, n, dtype, runs, repeats);
}

// PyTorch's times: { [precision]: [ms per size] }, or { error }.
async function timePyTorch(options) {
    const { python, problem } = findPython(["torch"], "pytorch");
    if (!python) {
        return { "error": problem };
    }
    const file = path.join(os.tmpdir(), `gradweaver-matrix-products-${process.pid}.json`);
    await writeFile(file, JSON.stringify(options.sizes.map((n) => ({ "op": "matmul", "attrs": {}, "operands": [{ "shape": [n, n] }, { "shape": [n, n] }], "output": [n, n] }))));
    const { lines, problem: failed } = await linesOf(python, [path.join(import.meta.dirname, "large_products_reference.py"), file, "--precisions", options.precisions.join(","), "--runs", String(options.runs)]);
    if (lines.length === 0) {
        return { "error": failed };
    }
    return Object.fromEntries(lines.map(({ precision, ms }) => [precision, ms]));
}

const tflops = (n, ms) => (2 * n ** 3 / ms / 1e9).toFixed(1);
const options = parseOptions(process.argv.slice(2));
const columns = [];
if (options.frameworks.includes("gradweaver")) {
    for (const backend of options.backends) {
        if (!(await BACKENDS[backend].isAvailable())) {
            console.log(`"${backend}": not here; passed over.`);
            continue;
        }
        const device = await BACKENDS[backend].createDevice({ "resource": `bench-matrix-products-${backend}` });
        for (const dtype of options.dtypes) {
            const times = [];
            for (const n of options.sizes) {
                times.push(await timeCase(device, backend, n, dtype, options.runs));
            }
            columns.push({ "title": `"${backend}" ${dtype}`, "ms": times.map((time) => time.ms), "kernels": times.map((time) => time.kernels.join(", ")) });
        }
        device.destroy();
    }
}
if (options.frameworks.includes("pytorch")) {
    const torch = await timePyTorch(options);
    if (torch.error) {
        console.log(`PyTorch: not measured (${torch.error})`);
    } else {
        options.precisions.forEach((precision) => columns.push({ "title": `PyTorch ${precision}`, "ms": torch[precision] }));
    }
}
console.log(`\nmatmul of n x n matrices, ms (TFLOPS), and the kernel\n  ${"".padEnd(26)}${options.sizes.map((n) => String(n).padStart(16)).join("")}`);
for (const column of columns) {
    console.log(`  ${column.title.padEnd(26)}${column.ms.map((ms, index) => `${ms.toFixed(3)} (${tflops(options.sizes[index], ms)})`.padStart(16)).join("")}  ${[...new Set(column.kernels ?? [])].join("; ")}`);
}
