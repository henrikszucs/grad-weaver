// Compares how fast GradWeaver trains with PyTorch, TensorFlow and TensorFlow.js: the benchmarks
// of workloads.mjs, each the same model in every framework (layers, initializers, optimizer and
// its settings, float32), trained on the same samples with the same batch size for the same
// steps, and timed the same way: the first steps, which compile, not timed, then the median of
// `--runs` timed passes over the other steps. A GPU is compared with GPUs and the CPU with CPUs;
// "×" is a framework's speed against GradWeaver's on the same kind of device (on the CPU, its
// fastest CPU backend, "wasm").
//
//   npm run bench:compare                          every benchmark, framework and device found
//   npm run bench:compare -- mnist shakespeare     only these benchmarks
//   npm run bench:compare -- --devices gpu         only GPUs (gpu, cpu)
//   npm run bench:compare -- --frameworks gradweaver,pytorch
//                                                  only these (gradweaver, pytorch, tensorflow, tfjs)
//   npm run bench:compare -- --steps 200 --runs 5  steps per benchmark (default 100), timed passes (3)
//   npm run bench:compare -- --threads 8           threads of GradWeaver's CPU backends (default 1)
//   npm run bench:compare -- --json results.json   also writes the results as JSON
//   npm run bench:compare -- --baseline old.json   shows each result's change since that file
//
// The other frameworks are optional: none is a dependency, and each is measured only where it is
// found, the others skipped with a line that says what is missing. PyTorch and TensorFlow run in
// Pythons of .venvs/, which npm run dependency makes, or of GRADWEAVER_PYTHON (see
// ../helpers/python.js and reference.py); TensorFlow.js where @tensorflow/tfjs (and, for the GPU,
// @tensorflow/tfjs-backend-webgpu) is installed (see tfjs.mjs). GradWeaver runs from dist/, as
// users get it (npm run builds first).

import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import gw from "gradweaver";
import { isDownloaded } from "../../../datasets/index.mjs";
import { measure } from "../shared/gradweaver.mjs";
import { findFrameworks, measurePython, measureTfjs, writeBenchmark } from "../shared/references.mjs";
import { BENCHMARKS, describeResult, samplesOf, WARMUP } from "../shared/workloads.mjs";

const FRAMEWORKS = ["gradweaver", "pytorch", "tensorflow", "tfjs"];

function parseOptions(args) {
    const options = { "names": [], "devices": ["gpu", "cpu"], "frameworks": FRAMEWORKS, "steps": 100, "runs": 3, "threads": 1, "json": null, "baseline": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--devices" || arg === "--frameworks") {
            options[arg.slice(2)] = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--steps" || arg === "--runs" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--json" || arg === "--baseline") {
            options[arg.slice(2)] = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (BENCHMARKS[arg]) {
            options.names.push(arg);
        } else {
            throw new Error(`There is no benchmark "${arg}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        }
    }
    if (!Number.isInteger(options.steps) || options.steps <= WARMUP || !Number.isInteger(options.runs) || options.runs < 1) {
        throw new Error(`--steps must be a whole number above ${WARMUP}, and --runs one of at least 1.`);
    }
    for (const framework of options.frameworks) {
        if (!FRAMEWORKS.includes(framework)) {
            throw new Error(`There is no framework "${framework}" to compare: ${FRAMEWORKS.join(", ")}.`);
        }
    }
    return options;
}

// GradWeaver's CPU backends, fastest first.
const CPU = ["wasm", "js"];
// A result's kind of device: "gpu", or "cpu" (GradWeaver's CPU backends among them).
const kindOf = (result) => (["cpu", ...CPU].includes(result.device) ? "cpu" : "gpu");

// What a result's device reads as: the device, its name, or its threads.
function deviceOf(result) {
    if (!result.device) {
        return "";
    }
    const detail = result.name ?? (result.threads ? `${result.threads} thread${result.threads === 1 ? "" : "s"}` : null);
    return detail ? `${result.device} (${detail})` : result.device;
}

// The GPU that WebGPU offers here, { name, driver }, or null.
async function gpuOf() {
    try {
        const { create, globals } = await import("webgpu");
        Object.assign(globalThis, globals);
        const adapter = await create([]).requestAdapter({ "powerPreference": "high-performance" });
        return adapter ? { "name": adapter.info.device || [adapter.info.vendor, adapter.info.architecture].join(" "), "driver": adapter.info.description } : null;
    } catch {
        return null;
    }
}

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(BENCHMARKS);
const others = findFrameworks(options.frameworks.filter((framework) => framework !== "gradweaver"));
const wants = (framework) => options.frameworks.includes(framework) && (framework === "gradweaver" || framework in others.found);
const backends = [];
for (const [backend, kind] of [["webgpu", "gpu"], ["vulkan", "gpu"], ["cuda", "gpu"], ...CPU.map((name) => [name, "cpu"])]) {
    if (wants("gradweaver") && options.devices.includes(kind) && await gw.backend.isAvailable(backend)) {
        backends.push(backend);
    }
}
const baseline = options.baseline ? JSON.parse(await readFile(options.baseline, "utf8")) : null;
const cpus = os.cpus();
const environment = {
    "date": new Date().toISOString(),
    "node": process.version,
    "platform": `${process.platform} ${process.arch}`,
    "cpu": `${cpus[0]?.model.trim() ?? "unknown"} (${cpus.length} threads)`,
    "gpu": await gpuOf()
};
console.log(`${environment.platform}, ${environment.cpu}, ${environment.gpu ? `${environment.gpu.name} (${environment.gpu.driver})` : "no GPU through WebGPU"}, Node ${environment.node}`);
console.log(`${options.steps} steps per benchmark, the first ${WARMUP} not timed, the median of ${options.runs} timed passes; float32`);
console.log("×: speed against GradWeaver's on the same kind of device (above 1: faster than GradWeaver)");
for (const [name, reason] of others.missing) {
    console.log(`${name} skipped: ${reason}`);
}
if (baseline) {
    console.log(`Changes since ${options.baseline} (${baseline.environment.date.slice(0, 10)}) in brackets`);
}

const columns = [["framework", 22], ["device", 36], ["ms/step", 9], ["samples/s", 11], ["×", 7], ["result", 16]];
const line = (values) => values.map((value, index) => (index < 2 || index === 5 ? String(value).padEnd(columns[index][1]) : String(value).padStart(columns[index][1]))).join("  ").trimEnd();
const results = [];
const folder = await mkdtemp(path.join(os.tmpdir(), "gradweaver-compare-"));
try {
    for (const name of names) {
        const benchmark = BENCHMARKS[name];
        console.log(`\n${name} (batch ${benchmark.batch})`);
        if (!(await isDownloaded(benchmark.dataset))) {
            console.log(`  no dataset ${benchmark.dataset}: skipped`);
            continue;
        }
        const samples = await samplesOf(benchmark);
        const measured = [];
        for (const backend of backends) {
            const resource = await gw.backend.addResource({ backend, ...(CPU.includes(backend) ? { "options": { "threads": options.threads } } : {}) });
            try {
                const { msPerStep, samplesPerSecond, result } = await measure(gw, benchmark, samples, resource, options);
                const device = CPU.includes(backend) ? { "threads": options.threads } : { "name": environment.gpu?.name };
                measured.push({ "framework": "GradWeaver", "version": gw.version, "device": backend, ...device, msPerStep, samplesPerSecond, result });
            } finally {
                await gw.backend.removeResource(resource);
            }
        }
        const python = ["pytorch", "tensorflow"].filter(wants);
        // TensorFlow.js's WebGPU runs on the GPU that GradWeaver's does.
        const named = (result) => (result.device === "webgpu" && !result.error ? { ...result, "name": environment.gpu?.name } : result);
        if (python.length > 0 || wants("tfjs")) {
            const where = path.join(folder, name);
            await mkdir(where);
            await writeBenchmark(where, { name, benchmark, samples, "train": samples.train(options.steps * benchmark.batch), "steps": options.steps, "warmup": WARMUP, "runs": options.runs });
            if (python.length > 0) {
                measured.push(...await measurePython(where, Object.fromEntries(python.map((framework) => [framework, others.found[framework]])), options.devices));
            }
            if (wants("tfjs")) {
                measured.push(...(await measureTfjs(where, options.devices)).map(named));
            }
        }
        // GPUs first, then CPUs; GradWeaver first in each.
        const ordered = [...measured].sort((a, b) => (kindOf(a) === kindOf(b) ? (b.framework === "GradWeaver") - (a.framework === "GradWeaver") : (kindOf(a) === "gpu" ? -1 : 1)));
        console.log(line(columns.map(([title]) => title)));
        for (const result of ordered) {
            const label = `${result.framework}${result.version ? ` ${result.version.replace(/\+.*$/, "")}` : ""}`;
            if (result.error) {
                console.log(line([label, deviceOf(result), "", "", "", result.error]));
                continue;
            }
            const ours = measured.find((other) => other.framework === "GradWeaver" && !other.error && kindOf(other) === kindOf(result));
            const before = baseline?.results.find((old) => old.benchmark === name && old.framework === result.framework && old.device === result.device && (old.threads ?? null) === (result.threads ?? null) && !old.error);
            const change = before ? ` (${result.msPerStep < before.msPerStep ? "" : "+"}${Math.round((result.msPerStep / before.msPerStep - 1) * 100)}%)` : "";
            console.log(line([
                label,
                deviceOf(result),
                `${result.msPerStep.toFixed(2)}${change}`,
                Math.round(result.samplesPerSecond).toLocaleString("en"),
                ours ? `${(ours.msPerStep / result.msPerStep).toFixed(2)}` : "",
                describeResult(result.result)
            ]));
        }
        results.push(...measured.map((result) => ({ "benchmark": name, "batch": benchmark.batch, ...result })));
    }
} finally {
    await rm(folder, { "recursive": true, "force": true });
}
if (options.json) {
    await writeFile(options.json, `${JSON.stringify({ environment, "steps": options.steps, "warmup": WARMUP, "runs": options.runs, "skipped": Object.fromEntries(others.missing), results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
