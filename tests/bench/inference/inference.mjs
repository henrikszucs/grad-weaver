// Compares how fast GradWeaver predicts with PyTorch, ONNX Runtime, TensorFlow and TensorFlow.js:
// the models of workloads.mjs, untrained (each framework's own He-normal start: speed does not
// depend on the values), at batch sizes of 1 and the benchmark's own. A call is a whole prediction,
// as a server makes one: the batch from host memory to the device, the model, and its scores back
// in host memory. The first WARMUP calls, which compile, are not timed, nor the passes of `--calls`
// calls after them until two in a row agree within SETTLE.tolerance (at most SETTLE.most: a GPU's
// clocks rise under load); then the median of `--runs` timed passes of `--calls` calls each. Every
// framework runs in a process of its own, GradWeaver too (this file with --worker), so that the
// datasets loaded here and their garbage do not land in its timings. A GPU is compared with GPUs and the CPU with CPUs; "×" is a
// framework's speed against GradWeaver's on the same kind of device and batch size; "parameters"
// shows that every framework built the same model. ONNX Runtime runs PyTorch's models, exported to
// ONNX (inference_reference.py); the training comparison is compare.mjs.
//
//   node tests/bench/inference/inference.mjs                        every benchmark, framework and device found
//   node tests/bench/inference/inference.mjs mnist shakespeare      only these benchmarks
//   node tests/bench/inference/inference.mjs --devices gpu          only GPUs (gpu, cpu)
//   node tests/bench/inference/inference.mjs --frameworks gradweaver,onnxruntime
//                                       only these (gradweaver, pytorch, onnxruntime, tensorflow, tfjs)
//   node tests/bench/inference/inference.mjs --batches 1,32,256     these batch sizes (default: 1 and the benchmark's)
//   node tests/bench/inference/inference.mjs --calls 200 --runs 5   calls per timed pass (default 100), passes (3)
//   node tests/bench/inference/inference.mjs --threads 8            threads of GradWeaver's CPU backends (default 1)
//   node tests/bench/inference/inference.mjs --json results.json    also writes the results as JSON
//
// The other frameworks are optional, found as compare.mjs finds them: PyTorch and TensorFlow in
// .venvs/ (npm run dependency); ONNX Runtime in PyTorch's Python, with pip install onnx onnxscript
// onnxruntime-gpu there; TensorFlow.js with npm install --no-save @tensorflow/tfjs
// @tensorflow/tfjs-backend-webgpu. GradWeaver runs from dist/ (npm run build first).

import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import gw from "gradweaver";
import { isDownloaded } from "../../../datasets/index.mjs";
import { findPython } from "../../helpers/python.js";
import { median, modelOf } from "../shared/gradweaver.mjs";
import { findFrameworks, linesOf } from "../shared/references.mjs";
import { BENCHMARKS, samplesOf } from "../shared/workloads.mjs";

const HERE = import.meta.dirname;
const WARMUP = 10;
const SETTLE = { "tolerance": 0.05, "most": 10 };
const FRAMEWORKS = ["gradweaver", "pytorch", "onnxruntime", "tensorflow", "tfjs"];
const CPU = ["wasm", "js"];

function parseOptions(args) {
    const options = { "names": [], "devices": ["gpu", "cpu"], "frameworks": FRAMEWORKS, "batches": null, "calls": 100, "runs": 3, "threads": 1, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--devices" || arg === "--frameworks") {
            options[arg.slice(2)] = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--batches") {
            options.batches = (args[++index] ?? "").split(",").map(Number);
        } else if (arg === "--calls" || arg === "--runs" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--json") {
            options.json = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (BENCHMARKS[arg]) {
            options.names.push(arg);
        } else {
            throw new Error(`There is no benchmark "${arg}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        }
    }
    const whole = (value) => Number.isInteger(value) && value >= 1;
    if (!whole(options.calls) || !whole(options.runs) || !(options.batches ?? [1]).every(whole)) {
        throw new Error("--calls, --runs and --batches must be whole numbers of at least 1.");
    }
    const unknown = options.frameworks.find((framework) => !FRAMEWORKS.includes(framework));
    if (unknown) {
        throw new Error(`There is no framework "${unknown}" to compare: ${FRAMEWORKS.join(", ")}.`);
    }
    return options;
}

// Which frameworks other than GradWeaver run here: { found: { framework: python or null }, missing }.
function findOthers(frameworks) {
    const { found, missing } = findFrameworks(frameworks.filter((framework) => ["pytorch", "tensorflow", "tfjs"].includes(framework)));
    if (frameworks.includes("onnxruntime")) {
        const { python, problem } = findPython(["numpy", "torch", "onnx", "onnxscript", "onnxruntime"], "pytorch");
        if (python) {
            found.onnxruntime = python;
        } else {
            missing.push(["ONNX Runtime", `${problem}; it runs in PyTorch's Python: pip install onnx onnxscript onnxruntime-gpu there`]);
        }
    }
    return { found, missing };
}

// The median milliseconds of a call, after WARMUP calls and passes until two agree (SETTLE) that
// are not timed.
async function timed(call, { calls, runs }) {
    for (let index = 0; index < WARMUP; index++) {
        await call();
    }
    const pass = async () => {
        const start = performance.now();
        for (let index = 0; index < calls; index++) {
            await call();
        }
        return (performance.now() - start) / calls;
    };
    for (let count = 0, last = await pass(); count < SETTLE.most; count++) {
        const next = await pass();
        if (Math.abs(next - last) <= SETTLE.tolerance * last) {
            break;
        }
        last = next;
    }
    const times = [];
    for (let run = 0; run < runs; run++) {
        const start = performance.now();
        for (let index = 0; index < calls; index++) {
            await call();
        }
        times.push((performance.now() - start) / calls);
    }
    return median(times);
}

// GradWeaver's results on a backend: one per batch size.
async function measureGradWeaver(backend, benchmark, samples, inputs, batches, options) {
    const resource = await gw.backend.addResource({ backend, ...(CPU.includes(backend) ? { "options": { "threads": options.threads } } : {}) });
    const model = await modelOf(gw, benchmark, samples, resource);
    const results = [];
    try {
        const parameters = model.summary().parameters;
        const size = samples.shape.reduce((a, b) => a * b, 1);
        const ints = samples.kind === "tokens" ? { "dtype": "int32" } : {};
        for (const batch of batches) {
            const values = inputs.subarray(0, batch * size);
            const msPerCall = await timed(async () => {
                const x = new gw.data.Tensor(values, [batch, ...samples.shape], ints);
                const scores = await model.predict(x);
                await scores.data();
                x.dispose();
                scores.dispose();
            }, options);
            const device = CPU.includes(backend) ? { "threads": options.threads } : {};
            results.push({ "framework": "GradWeaver", "version": gw.version, "device": backend, ...device, batch, msPerCall, "samplesPerSecond": batch / msPerCall * 1000, parameters });
        }
    } finally {
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
    return results;
}

// The other frameworks' results on a benchmark written into `folder`, each in a process of its
// own; TensorFlow on one CPU thread in one more, since its threads cannot change once it started.
async function measureOthers(folder, found, devices) {
    const runs = [];
    for (const framework of ["pytorch", "onnxruntime", "tensorflow"].filter((name) => name in found)) {
        runs.push([framework, found[framework], [path.join(HERE, "inference_reference.py"), folder, "--framework", framework, "--devices", devices.join(",")]]);
        if (framework === "tensorflow" && devices.includes("cpu")) {
            runs.push([framework, found[framework], [path.join(HERE, "inference_reference.py"), folder, "--framework", framework, "--devices", "cpu", "--threads", "1"]]);
        }
    }
    if ("tfjs" in found) {
        runs.push(["tfjs", process.execPath, [path.join(HERE, "inference-tfjs.mjs"), folder, "--devices", devices.join(",")]]);
    }
    const results = [];
    for (const [framework, command, args] of runs) {
        const { lines, problem } = await linesOf(command, args);
        results.push(...(problem === null ? lines : [{ framework, "error": problem }]));
    }
    return results;
}

// GradWeaver's results in a process of its own: --worker <folder> <backend>, the folder holding
// spec.json and inputs.bin as the other frameworks get them; one line of JSON per batch size.
if (process.argv[2] === "--worker") {
    const [folder, backend] = process.argv.slice(3);
    const spec = JSON.parse(await readFile(path.join(folder, "spec.json"), "utf8"));
    const bytes = await readFile(path.join(folder, "inputs.bin"));
    const inputs = new (spec.dtype === "int32" ? Int32Array : Float32Array)(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const samples = { "shape": spec.shape, "outputs": spec.outputs, "kind": spec.kind };
    try {
        for (const result of await measureGradWeaver(backend, spec.benchmark, samples, inputs, spec.batches, spec)) {
            console.log(JSON.stringify(result));
        }
    } catch (error) {
        console.log(JSON.stringify({ "framework": "GradWeaver", "device": backend, "error": error.message }));
    }
    process.exit(0);
}

const kindOf = (result) => (["cpu", ...CPU].includes(result.device) ? "cpu" : "gpu");
const deviceOf = (result) => (result.device ? `${result.device}${result.threads ? ` (${result.threads} thread${result.threads === 1 ? "" : "s"})` : ""}` : "");

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(BENCHMARKS);
const others = findOthers(options.frameworks);
const backends = [];
for (const [backend, kind] of [["webgpu", "gpu"], ["vulkan", "gpu"], ["cuda", "gpu"], ...CPU.map((name) => [name, "cpu"])]) {
    if (options.frameworks.includes("gradweaver") && options.devices.includes(kind) && await gw.backend.isAvailable(backend)) {
        backends.push(backend);
    }
}
const cpus = os.cpus();
const environment = { "date": new Date().toISOString(), "node": process.version, "platform": `${process.platform} ${process.arch}`, "cpu": `${cpus[0]?.model.trim() ?? "unknown"} (${cpus.length} threads)` };
console.log(`${environment.platform}, ${environment.cpu}, Node ${environment.node}`);
console.log(`Inference: ${WARMUP} calls not timed, and passes until two agree within ${100 * SETTLE.tolerance}% (at most ${SETTLE.most}), then the median of ${options.runs} passes of ${options.calls} calls; a call is host memory to scores in host memory; float32; each framework in a process of its own`);
console.log("×: speed against GradWeaver's on the same kind of device and batch size (above 1: faster than GradWeaver)");
for (const [name, reason] of others.missing) {
    console.log(`${name} skipped: ${reason}`);
}

const columns = [["framework", 22], ["device", 16], ["batch", 6], ["ms/call", 9], ["samples/s", 11], ["×", 7], ["parameters", 11]];
const line = (values) => values.map((value, index) => (index < 2 || index === 7 ? String(value).padEnd(columns[index]?.[1] ?? 0) : String(value).padStart(columns[index][1]))).join("  ").trimEnd();
const results = [];
const folder = await mkdtemp(path.join(os.tmpdir(), "gradweaver-inference-"));
try {
    for (const name of names) {
        const benchmark = BENCHMARKS[name];
        if (!(await isDownloaded(benchmark.dataset))) {
            console.log(`\n${name}: no dataset ${benchmark.dataset}, skipped`);
            continue;
        }
        const samples = await samplesOf(benchmark);
        const batches = options.batches ?? [...new Set([1, benchmark.batch])];
        const largest = Math.max(...batches);
        const size = samples.shape.reduce((a, b) => a * b, 1);
        const inputs = samples.kind === "tokens" ? new Int32Array(largest * size) : new Float32Array(largest * size);
        for (let index = 0; index < largest; index++) {
            inputs.set(samples.test[index % samples.test.length].x, index * size);
        }
        const measured = [];
        const where = path.join(folder, name);
        await mkdir(where);
        await writeFile(path.join(where, "inputs.bin"), new Uint8Array(inputs.buffer));
        const spec = { name, benchmark, "kind": samples.kind, "shape": samples.shape, "outputs": samples.outputs, "dtype": samples.kind === "tokens" ? "int32" : "float32", batches, "warmup": WARMUP, "settle": SETTLE, "calls": options.calls, "runs": options.runs, "threads": options.threads };
        await writeFile(path.join(where, "spec.json"), JSON.stringify(spec));
        for (const backend of backends) {
            const { lines, problem } = await linesOf(process.execPath, [import.meta.filename, "--worker", where, backend]);
            measured.push(...(problem === null ? lines : [{ "framework": "GradWeaver", "device": backend, "error": problem }]));
        }
        if (Object.keys(others.found).length > 0) {
            measured.push(...await measureOthers(where, others.found, options.devices));
        }
        console.log(`\n${name}`);
        console.log(line(columns.map(([title]) => title)));
        const order = (result) => [kindOf(result) === "gpu" ? 0 : 1, result.batch ?? 0, result.framework === "GradWeaver" ? 0 : 1];
        const sorted = [...measured].sort((a, b) => order(a).reduce((difference, value, index) => difference || value - order(b)[index], 0));
        for (const result of sorted) {
            const label = `${result.framework}${result.version ? ` ${result.version.replace(/\+.*$/, "")}` : ""}`;
            if (result.error) {
                console.log(line([label, deviceOf(result), "", "", "", "", "", result.error]));
                continue;
            }
            const ours = measured.find((other) => other.framework === "GradWeaver" && !other.error && kindOf(other) === kindOf(result) && other.batch === result.batch);
            console.log(line([label, deviceOf(result), result.batch, result.msPerCall.toFixed(3), Math.round(result.samplesPerSecond).toLocaleString("en"), ours ? (ours.msPerCall / result.msPerCall).toFixed(2) : "", result.parameters.toLocaleString("en")]));
        }
        results.push(...measured.map((result) => ({ "benchmark": name, ...result })));
    }
} finally {
    await rm(folder, { "recursive": true, "force": true });
}
if (options.json) {
    await writeFile(options.json, `${JSON.stringify({ environment, "warmup": WARMUP, "settle": SETTLE, "calls": options.calls, "runs": options.runs, "skipped": Object.fromEntries(others.missing), results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
