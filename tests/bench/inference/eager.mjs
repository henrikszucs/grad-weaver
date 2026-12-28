// What an op on tensors costs outside a model (docs/plans/done/2026-12-28-eager-ops.md): GradWeaver's eager
// ops (gw.ops.eager) and Computations (gw.ops.Computation) on each backend, beside TensorFlow.js's
// eager ops ("cpu" and "webgpu" in Node) and PyTorch's (its CPU on one thread, and CUDA), where they
// are installed. Each framework and backend runs in a process of its own, one after another:
// eager-cases.mjs, eager-tfjs.mjs and eager_reference.py. The cases: a cached call of exp and add
// on 1, 10^3 and 10^6 values (callUs: a call awaited; throughputUs: many calls and one wait for the
// device at the end, per call); a shape not seen before; ten element-wise ops as ten calls and as
// one Computation; Stable Diffusion's DDIM step as its example computes it and as one Computation.
//
//   node tests/bench/inference/eager.mjs                          every backend and framework found
//   node tests/bench/inference/eager.mjs --backends js,cuda       these backends of GradWeaver
//   node tests/bench/inference/eager.mjs --frameworks pytorch     and of the others these ("none")
//   node tests/bench/inference/eager.mjs --threads 8              threads of the CPU backends
//   node tests/bench/inference/eager.mjs --quick                  fewer calls: a check, not a baseline
//   node tests/bench/inference/eager.mjs --json                   the lines of every case, not the table
//
// It uses the sources (src/). TensorFlow.js is not a dependency: npm install --no-save
// @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu

import { spawnSync } from "node:child_process";
import path from "node:path";
import { findPython } from "../../helpers/python.js";

const HERE = import.meta.dirname;

function parse(argv) {
    const options = { "backends": ["js", "wasm", "webgpu", "vulkan", "cuda"], "frameworks": ["tfjs", "pytorch"], "threads": "1", "quick": false, "json": false };
    for (let index = 0; index < argv.length; index++) {
        const [name, value] = [argv[index], argv[index + 1]];
        if (name === "--quick" || name === "--json") {
            options[name.slice(2)] = true;
        } else if (["--backends", "--frameworks", "--threads"].includes(name) && value !== undefined) {
            options[name.slice(2)] = name === "--threads" ? value : value.split(",").filter((each) => each !== "none");
            index++;
        } else {
            throw new Error(`Unknown option ${name}: see the comment at the top of eager.mjs.`);
        }
    }
    return options;
}

const options = parse(process.argv.slice(2));
const quick = options.quick ? ["--quick"] : [];

// The runs: [label, command, args].
const runs = options.backends.map((backend) => [`GradWeaver ${backend}`, process.execPath, [path.join(HERE, "eager-cases.mjs"), backend, ...quick, "--threads", options.threads]]);
if (options.frameworks.includes("tfjs")) {
    runs.push(...["cpu", "webgpu"].map((backend) => [`TensorFlow.js ${backend}`, process.execPath, [path.join(HERE, "eager-tfjs.mjs"), backend, ...quick]]));
}
if (options.frameworks.includes("pytorch")) {
    const { python, problem } = findPython(["torch"], "pytorch");
    if (python) {
        runs.push(...["cpu", "cuda"].map((device) => [`PyTorch ${device}`, python, ["-I", path.join(HERE, "eager_reference.py"), device, ...quick]]));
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

// The table: a row per framework and backend.
function printTable(all) {
    const rows = new Map();
    for (const line of all) {
        const key = `${line.framework} ${line.backend ?? ""}`.trim();
        rows.set(key, [...(rows.get(key) ?? []), line]);
    }
    const shown = (value) => (value === undefined ? "" : String(value));
    const pair = (timing) => (timing ? `${timing.callUs} / ${timing.throughputUs}` : "");
    const header = ["", "exp of 1", "add of 10^3", "add of 10^6", "reduceSum of 10^6", "new shape (ms)", "10 ops, 10^3: eager / one step", "10 ops, 10^6", "DDIM: read back / one step / eager", "held"];
    const table = [header];
    for (const [key, of] of rows) {
        const find = (name, size) => of.find((line) => line.case === name && (size === undefined || line.size === size));
        const error = of.find((line) => line.error);
        if (error) {
            table.push([key, `(${error.error})`]);
            continue;
        }
        const ten = (size) => {
            const line = find("10 element-wise ops", size);
            return line ? `${shown(line.eager?.throughputUs)} / ${shown(line.computation?.throughputUs)}` : "";
        };
        const ddim = find("DDIM step");
        const shapes = find("exp, a new shape each call")?.firstMs ?? [];
        const held = find("held by kept steps");
        table.push([
            key,
            pair(find("exp", 1)),
            pair(find("add", 1000)),
            pair(find("add", 1000000)),
            pair(find("reduceSum", 1000000)),
            shapes.length > 0 ? `${Math.min(...shapes)}–${Math.max(...shapes)}` : "",
            ten(1000),
            ten(1000000),
            ddim ? `${shown(ddim.asItIs?.throughputUs)} / ${shown(ddim.computation?.throughputUs)} / ${shown(ddim.eager?.throughputUs)}` : "",
            held ? `${Math.round(held.heldBytes / 1024)} KB` : ""
        ]);
    }
    const widths = header.map((_, column) => Math.max(...table.map((row) => (row[column] ?? "").length)));
    console.log("Times in µs: a call awaited / per call over many and one wait for the device, its work included.");
    for (const row of table) {
        console.log(row.map((cell, column) => (cell ?? "").padEnd(widths[column])).join("  "));
    }
}
