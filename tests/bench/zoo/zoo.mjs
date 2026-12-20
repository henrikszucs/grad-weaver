// The model zoo's benchmark (docs/plans/done/2026-12-20-model-zoo.md, step 2): each network of the zoo
// (networks.mjs: the ports of tests/zoo/models/) by the clock on every backend here, beside
// PyTorch's own implementation of it (zoo_reference.py, on the models of tests/zoo/python/),
// timed alike (timing.mjs): a training step, as one fit() of many batches whose next is loaded
// while one runs, and a prediction of a batch, its input on the device. float32 (PyTorch's TF32
// off) on every backend, bfloat16 on the GPUs (compile.precision; PyTorch's autocast). A GPU
// backend is set beside PyTorch on CUDA, a CPU one beside PyTorch on the CPU with as many threads;
// "times" is how many times as long PyTorch takes (above 1: GradWeaver is faster). PyTorch's batch
// stays on the device; GradWeaver's are loaded and sent while the step before runs.
// zoo-browser.mjs times the networks in a browser.
//
//   node tests/bench/zoo/zoo.mjs                           every network, backend and precision here
//   node tests/bench/zoo/zoo.mjs resnet18 --backends cuda,vulkan --precisions bfloat16
//   --batches 20 (a timed fit's), --runs 3 (fits timed, the least), --warm-up 8 (seconds before),
//   --threads 8 (the CPU backends', and PyTorch's on the CPU), --frameworks gradweaver,pytorch,
//   --json results.json, --baseline old.json (each time's change since that file)
//
// It runs the sources (src/); "vulkan" and "cuda" need Node 26.9 or later. PyTorch is optional:
// .venvs/pytorch/ (npm run dependency -- pytorch), or GRADWEAVER_PYTHON.

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import gw from "../../../src/index.js";
import { findPython } from "../../helpers/python.js";
import { NETWORKS } from "./networks.mjs";
import { predictionTime, stepTime } from "./timing.mjs";

const GPUS = new Set(["webgpu", "vulkan", "cuda"]);
const REFERENCE = fileURLToPath(new URL("zoo_reference.py", import.meta.url));

function parse(argv) {
    const options = {
        "names": [], "backends": ["wasm", "webgpu", "vulkan", "cuda"], "precisions": ["float32", "bfloat16"], "batches": 20, "runs": 3,
        "warmUp": 8, "threads": 8, "frameworks": ["gradweaver", "pytorch"], "json": null, "baseline": null
    };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (["--backends", "--precisions", "--frameworks"].includes(arg)) {
            options[arg.slice(2)] = (argv[++index] ?? "").split(",").filter((each) => each !== "");
        } else if (["--batches", "--runs", "--threads"].includes(arg)) {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg === "--warm-up") {
            options.warmUp = Number(argv[++index]);
        } else if (arg === "--json" || arg === "--baseline") {
            options[arg.slice(2)] = argv[++index];
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// Where a row ran: a backend of GradWeaver's, a device of PyTorch's.
const placeOf = (row) => (row.framework === "pytorch" ? `PyTorch on ${row.device}` : `"${row.backend}"`);

const lineOf = (row) => (row.error
    ? `  ${row.network} ${row.precision} on ${placeOf(row)}: ${row.error}`
    : `  ${row.network} ${row.precision.padEnd(8)} ${placeOf(row).padEnd(16)} batch ${String(row.batch).padStart(3)}: a step ${row.step.toFixed(2).padStart(8)} ms (${Math.round(row.batch / row.step * 1000).toLocaleString("en")} samples/s), a prediction ${row.prediction.toFixed(2)} ms`);

// GradWeaver's rows: each network on each backend here, in the precisions it is timed in there.
async function gradweaverRows(options) {
    const rows = [];
    for (const name of options.names) {
        const network = NETWORKS[name];
        for (const backend of options.backends) {
            if (!(await gw.backend.isAvailable(backend))) {
                console.log(`  ${name} on "${backend}": not available here`);
                continue;
            }
            const gpu = GPUS.has(backend);
            const resource = await gw.backend.addResource({ backend, "options": gpu ? {} : { "threads": options.threads } });
            for (const precision of options.precisions.filter((each) => gpu || each === "float32")) {
                const batch = gpu ? network.batch : network.cpuBatch;
                const row = { "framework": "gradweaver", "version": gw.version, "network": name, backend, precision, batch };
                try {
                    const model = await network.create(gw, { "resources": [resource], "compile": precision === "float32" ? undefined : { precision } });
                    try {
                        row.step = await stepTime(model, network, batch, { "batches": options.batches, "runs": options.runs, "warmUp": options.warmUp * 1000 });
                        row.prediction = await predictionTime(model, network, batch, resource, backend);
                    } finally {
                        await model.dispose();
                    }
                } catch (error) {
                    row.error = `${error.name}: ${String(error.message).split("\n")[0]}`;
                }
                rows.push(row);
                console.log(lineOf(row));
            }
            await gw.backend.removeResource(resource);
        }
    }
    return rows;
}

// PyTorch's rows (zoo_reference.py): on CUDA where a GPU backend is timed, on the CPU where a CPU one is.
function pytorchRows(options) {
    const { python, problem } = findPython(["torch", "torchvision"], "pytorch");
    if (problem) {
        console.log(`  PyTorch: not timed (${problem})`);
        return [];
    }
    // CUDA in each precision where a GPU backend is timed, the CPU in float32 where a CPU one is.
    const gpu = options.backends.some((backend) => GPUS.has(backend));
    const cpu = options.backends.some((backend) => !GPUS.has(backend));
    const cases = [
        ...(gpu ? options.precisions.map((precision) => ({ "device": "cuda", precision })) : []),
        ...(cpu && options.precisions.includes("float32") ? [{ "device": "cpu", "precision": "float32" }] : [])
    ];
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-zoo-bench-"));
    try {
        const networks = options.names.map((name) => ({ name, "batch": NETWORKS[name].batch, "cpuBatch": NETWORKS[name].cpuBatch, "pytorch": NETWORKS[name].pytorch }));
        writeFileSync(join(folder, "spec.json"), JSON.stringify({ networks, cases, "threads": options.threads, "steps": options.batches, "runs": options.runs }));
        const run = spawnSync(python, [REFERENCE, join(folder, "spec.json")], { "encoding": "utf8", "windowsHide": true, "timeout": 3600000, "env": { ...process.env, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1" } });
        if (run.status !== 0) {
            console.log(`  PyTorch failed (${run.error?.message ?? `status ${run.status}`}): ${run.stderr.trim().split("\n").slice(-3).join(" ")}`);
        }
        const rows = run.stdout.split("\n").filter((line) => line.startsWith("{")).map((line) => JSON.parse(line));
        rows.forEach((row) => console.log(lineOf(row)));
        return rows;
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// GradWeaver's rows beside PyTorch's: for each, how many times as long PyTorch takes a step and a
// prediction on the same kind of device.
function comparisons(rows) {
    const pytorch = (row) => rows.find((other) => other.framework === "pytorch" && !other.error && other.network === row.network && other.precision === row.precision && other.device === (GPUS.has(row.backend) ? "cuda" : "cpu"));
    return rows.filter((row) => row.framework === "gradweaver" && !row.error).map((row) => {
        const other = pytorch(row);
        return other === undefined ? null : `  ${row.network} ${row.precision.padEnd(8)} ${placeOf(row).padEnd(10)} beside ${placeOf(other)}: a step ${(other.step / row.step).toFixed(2)} times, a prediction ${(other.prediction / row.prediction).toFixed(2)} times`;
    }).filter((line) => line !== null);
}

// Each row's change since a baseline's row of the same framework, network, place and precision.
function changes(rows, baseline) {
    const key = (row) => [row.framework, row.network, row.backend ?? row.device, row.precision].join(" ");
    const before = new Map(baseline.results.filter((row) => !row.error).map((row) => [key(row), row]));
    return rows.filter((row) => !row.error && before.has(key(row))).map((row) => {
        const old = before.get(key(row));
        const percent = (now, then) => `${now > then ? "+" : ""}${((now / then - 1) * 100).toFixed(0)}%`;
        return `  ${row.network} ${row.precision.padEnd(8)} ${placeOf(row).padEnd(16)} a step ${old.step.toFixed(2)} -> ${row.step.toFixed(2)} ms (${percent(row.step, old.step)}), a prediction ${old.prediction.toFixed(2)} -> ${row.prediction.toFixed(2)} ms (${percent(row.prediction, old.prediction)})`;
    });
}

const options = parse(process.argv.slice(2));
const rows = [];
for (const name of options.names) {
    console.log(`${name}: ${NETWORKS[name].title}`);
}
if (options.frameworks.includes("gradweaver")) {
    console.log("\nGradWeaver:");
    rows.push(...await gradweaverRows(options));
}
if (options.frameworks.includes("pytorch")) {
    console.log("\nPyTorch:");
    rows.push(...pytorchRows(options));
}
const beside = comparisons(rows);
if (beside.length > 0) {
    console.log("\nHow many times as long PyTorch takes:");
    beside.forEach((line) => console.log(line));
}
if (options.baseline) {
    console.log(`\nSince ${options.baseline}:`);
    changes(rows, JSON.parse(readFileSync(options.baseline, "utf8"))).forEach((line) => console.log(line));
}
if (options.json) {
    writeFileSync(options.json, `${JSON.stringify({ "date": new Date().toISOString(), "options": { ...options, "json": undefined, "baseline": undefined }, "results": rows }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
