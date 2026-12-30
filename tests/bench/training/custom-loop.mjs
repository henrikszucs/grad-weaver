// What a training loop of one's own over a model costs (docs/plans/done/2026-12-30-training-loops-over-models.md):
// a training step of the benchmarks' networks (workloads.mjs: mnist-cnn, cifar10-cnn, shakespeare)
// and of ResNet-18 on CIFAR's 32 x 32 images, by fit() and by a loop, a Computation that writes
// fit()'s step out (ops.update()), on each backend; a loop of PyTorch's own (forward, backward,
// optimizer.step()) on its CPU and on CUDA beside them, where it is installed. Each framework and
// backend runs in a process of its own, one after another: custom-loop-cases.mjs and
// custom_loop_reference.py. The times are of steps one after the other, on random samples held on
// the host, after a warm-up (8 s on a GPU, so that it is at its clocks): the least of three rounds,
// fit()'s and the loop's in turns.
//
//   node tests/bench/training/custom-loop.mjs                           every backend and PyTorch
//   node tests/bench/training/custom-loop.mjs --backends cuda,js        these backends of GradWeaver
//   node tests/bench/training/custom-loop.mjs --frameworks none         and no PyTorch
//   node tests/bench/training/custom-loop.mjs --devices cuda            PyTorch on these devices (cpu, cuda)
//   node tests/bench/training/custom-loop.mjs --networks resnet18       these networks
//   node tests/bench/training/custom-loop.mjs --threads 8               threads of the CPU backends and PyTorch's CPU
//   node tests/bench/training/custom-loop.mjs --precision bfloat16      the models in bfloat16 (PyTorch's autocast)
//   node tests/bench/training/custom-loop.mjs --quick                   fewer steps: a check, not a baseline
//   node tests/bench/training/custom-loop.mjs --json                    the lines of every case, not the table
//
// It uses the sources (src/).

import { spawnSync } from "node:child_process";
import path from "node:path";
import { findPython } from "../../helpers/python.js";

const HERE = import.meta.dirname;
const NETWORKS = "mnist-cnn,cifar10-cnn,shakespeare,resnet18";

function parse(argv) {
    const options = { "backends": ["js", "wasm", "webgpu", "vulkan", "cuda"], "frameworks": ["pytorch"], "devices": ["cpu", "cuda"], "networks": NETWORKS, "threads": "8", "precision": "float32", "quick": false, "json": false };
    for (let index = 0; index < argv.length; index++) {
        const [name, value] = [argv[index], argv[index + 1]];
        if (name === "--quick" || name === "--json") {
            options[name.slice(2)] = true;
        } else if (["--backends", "--frameworks", "--devices"].includes(name) && value !== undefined) {
            options[name.slice(2)] = value.split(",").filter((each) => each !== "none");
            index++;
        } else if (["--networks", "--threads", "--precision"].includes(name) && value !== undefined) {
            options[name.slice(2)] = value;
            index++;
        } else {
            throw new Error(`Unknown option ${name}: see the comment at the top of custom-loop.mjs.`);
        }
    }
    return options;
}

const options = parse(process.argv.slice(2));
const shared = [...(options.quick ? ["--quick"] : []), "--threads", options.threads, "--networks", options.networks, "--precision", options.precision];

// The runs: [label, command, args].
const runs = options.backends.map((backend) => [`GradWeaver ${backend}`, process.execPath, [path.join(HERE, "custom-loop-cases.mjs"), backend, ...shared]]);
if (options.frameworks.includes("pytorch")) {
    const { python, problem } = findPython(["torch", "torchvision"], "pytorch");
    if (python) {
        runs.push(...["cpu", "cuda"].filter((device) => options.devices.includes(device)).map((device) => [`PyTorch ${device}`, python, ["-I", path.join(HERE, "custom_loop_reference.py"), device, ...shared]]));
    } else {
        console.log(`PyTorch: ${problem}`);
    }
}

const lines = [];
for (const [label, command, args] of runs) {
    const { stdout, stderr, status, error } = spawnSync(command, args, { "encoding": "utf8", "maxBuffer": 64 * 2 ** 20, "timeout": 30 * 60 * 1000 });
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

// The table: a row per framework and backend, a column per network and way (fit(), a loop).
function printTable(all) {
    const networks = options.networks.split(",");
    const ways = ["fit()", "a loop"];
    const rows = new Map();
    for (const line of all) {
        const key = `${line.framework} ${line.backend ?? ""}`.trim();
        rows.set(key, [...(rows.get(key) ?? []), line]);
    }
    const header = ["", ...networks.flatMap((network) => ways.map((way) => `${network}, ${way}`))];
    const table = [header];
    for (const [key, of] of rows) {
        const error = of.find((line) => line.error && line.network === undefined);
        if (error) {
            table.push([key, `(${error.error})`]);
            continue;
        }
        const cell = (network, way) => {
            const line = of.find((each) => each.network === network && (each.way === way || each.error));
            return line ? (line.error ? `(${line.error})` : String(line.ms)) : "";
        };
        table.push([key, ...networks.flatMap((network) => ways.map((way) => cell(network, way)))]);
    }
    const widths = header.map((_, column) => Math.max(...table.map((row) => (row[column] ?? "").length)));
    console.log(`A training step in ${options.precision}, ms, the least of ${options.quick ? "a round" : "three rounds"} (the benchmarks' batches: 128, 128, 64; ResNet-18's 32). PyTorch's is a loop of its own.`);
    for (const row of table) {
        console.log(row.map((cell, column) => (cell ?? "").padEnd(widths[column])).join("  "));
    }
}
