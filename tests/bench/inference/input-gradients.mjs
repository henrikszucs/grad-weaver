// What a model in a Computation costs (docs/plans/done/2026-12-30-models-in-computations.md): ResNet-18
// on CIFAR's 32 x 32 images, at batches of 1 and 32, by predict(), by ops.predict() in a
// Computation, and by ops.predict() with the gradient of each image's score of a class with
// respect to the images (a saliency map's, an adversarial example's), on each backend; PyTorch's
// prediction and its gradient (torch.autograd.grad) on its CPU and on CUDA beside them, where it is
// installed. Each framework and backend runs in a process of its own, one after another:
// input-gradients-cases.mjs and input_gradients_reference.py. The times are the median of calls
// awaited, each with its results read on the host, and the first call (its compilation) apart.
//
//   node tests/bench/inference/input-gradients.mjs                        every backend and PyTorch
//   node tests/bench/inference/input-gradients.mjs --backends cuda,js     these backends of GradWeaver
//   node tests/bench/inference/input-gradients.mjs --frameworks none      and no PyTorch
//   node tests/bench/inference/input-gradients.mjs --devices cuda         PyTorch on these devices (cpu, cuda)
//   node tests/bench/inference/input-gradients.mjs --threads 8            threads of the CPU backends and PyTorch's CPU
//   node tests/bench/inference/input-gradients.mjs --batches 1,32,128     the batch sizes
//   node tests/bench/inference/input-gradients.mjs --precision bfloat16   the model in bfloat16 (PyTorch's autocast)
//   node tests/bench/inference/input-gradients.mjs --quick                fewer calls: a check, not a baseline
//   node tests/bench/inference/input-gradients.mjs --json                 the lines of every case, not the table
//
// It uses the sources (src/).

import { spawnSync } from "node:child_process";
import path from "node:path";
import { findPython } from "../../helpers/python.js";

const HERE = import.meta.dirname;

function parse(argv) {
    const options = { "backends": ["js", "wasm", "webgpu", "vulkan", "cuda"], "frameworks": ["pytorch"], "devices": ["cpu", "cuda"], "threads": "8", "batches": "1,32", "precision": "float32", "quick": false, "json": false };
    for (let index = 0; index < argv.length; index++) {
        const [name, value] = [argv[index], argv[index + 1]];
        if (name === "--quick" || name === "--json") {
            options[name.slice(2)] = true;
        } else if (["--backends", "--frameworks", "--devices"].includes(name) && value !== undefined) {
            options[name.slice(2)] = value.split(",").filter((each) => each !== "none");
            index++;
        } else if (["--threads", "--batches", "--precision"].includes(name) && value !== undefined) {
            options[name.slice(2)] = value;
            index++;
        } else {
            throw new Error(`Unknown option ${name}: see the comment at the top of input-gradients.mjs.`);
        }
    }
    return options;
}

const options = parse(process.argv.slice(2));
const shared = [...(options.quick ? ["--quick"] : []), "--threads", options.threads, "--batches", options.batches, "--precision", options.precision];

// The runs: [label, command, args].
const runs = options.backends.map((backend) => [`GradWeaver ${backend}`, process.execPath, [path.join(HERE, "input-gradients-cases.mjs"), backend, ...shared]]);
if (options.frameworks.includes("pytorch")) {
    const { python, problem } = findPython(["torch", "torchvision"], "pytorch");
    if (python) {
        runs.push(...["cpu", "cuda"].filter((device) => options.devices.includes(device)).map((device) => [`PyTorch ${device}`, python, ["-I", path.join(HERE, "input_gradients_reference.py"), device, ...shared]]));
    } else {
        console.log(`PyTorch: ${problem}`);
    }
}

const lines = [];
for (const [label, command, args] of runs) {
    const { stdout, stderr, status, error } = spawnSync(command, args, { "encoding": "utf8", "maxBuffer": 64 * 2 ** 20, "timeout": 20 * 60 * 1000 });
    const found = (stdout ?? "").split("\n").filter((line) => line.startsWith("{")).map((line) => JSON.parse(line));
    if (found.length === 0) {
        found.push({ "framework": label, "error": error?.message ?? `exit ${status}: ${(stderr ?? "").trim().split("\n").at(-1)}` });
    }
    lines.push(...found);
    if (options.json) {
        found.forEach((line) => console.log(JSON.stringify(line)));
    } else {
        process.stderr.write(`${label}: ${found.length} lines\n`);
    }
}
if (!options.json) {
    printTable(lines);
}

// The table: a row per framework and backend, a column per case and batch.
function printTable(all) {
    const cases = ["predict()", "ops.predict()", "ops.predict() and the gradient"];
    const batches = options.batches.split(",").map(Number);
    const rows = new Map();
    for (const line of all) {
        const key = `${line.framework} ${line.backend ?? ""}`.trim();
        rows.set(key, [...(rows.get(key) ?? []), line]);
    }
    const header = ["", ...batches.flatMap((batch) => cases.map((name) => `${name}, ${batch}`))];
    const table = [header];
    for (const [key, of] of rows) {
        const error = of.find((line) => line.error);
        if (error) {
            table.push([key, `(${error.error})`]);
            continue;
        }
        const cell = (batch, name) => {
            const line = of.find((each) => each.batch === batch && each.case === name);
            return line ? `${line.ms} (${line.firstMs})` : "";
        };
        table.push([key, ...batches.flatMap((batch) => cases.map((name) => cell(batch, name)))]);
    }
    const widths = header.map((_, column) => Math.max(...table.map((row) => (row[column] ?? "").length)));
    console.log(`ResNet-18 on 32 x 32 images in ${options.precision}: ms of a call, its results read (the first call's in brackets). PyTorch's gradient is torch.autograd.grad.`);
    for (const row of table) {
        console.log(row.map((cell, column) => (cell ?? "").padEnd(widths[column])).join("  "));
    }
}
