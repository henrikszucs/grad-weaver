// Fine-tuning a trained network by the clock (docs/plans/done/2026-12-31-nested-models.md, step 4):
// MobileNetV3-Small's ImageNet network as PyTorch's exporter writes it to ONNX, imported, nested
// (gw.layers.Nested) cut at its pooled features under a new Dense layer of 100 scores, on made-up
// 224 x 224 images, on every backend here beside PyTorch's network cut the same
// (zoo_fine_tuning_reference.py): a training step with the network frozen (the exporter's default
// file, `trainable: false`), one with the whole of it trained (the file that keeps its batch
// normalizations apart, `training: false`), timed as zoo.mjs times the zoo's networks (timing.mjs),
// and as a loop of one's own (ops.loss(), ops.update()) whose batch stays on the device, as
// PyTorch's does (fit() loads 77 MB of images at batch 128 while a step runs, which a frozen step,
// about a prediction's work, waits for); and a prediction of the frozen model. float32 on every
// backend (PyTorch's TF32 off), bfloat16 on the GPUs (compile.precision; PyTorch's autocast); a GPU
// backend beside PyTorch on CUDA, a CPU one beside PyTorch on the CPU with as many threads; "times"
// is how many times as long PyTorch takes (above 1: GradWeaver is faster).
//
//   node tests/bench/zoo/zoo-fine-tuning.mjs                   every backend and precision here
//   node tests/bench/zoo/zoo-fine-tuning.mjs --backends cuda,vulkan --precisions bfloat16
//   --batches 20 (a timed fit's), --runs 3 (fits timed, the least), --warm-up 8 (seconds before),
//   --threads 8 (the CPU backends', and PyTorch's on the CPU), --frameworks gradweaver,pytorch,
//   --json results.json
//
// It needs PyTorch (.venvs/pytorch/, npm run dependency -- pytorch, or GRADWEAVER_PYTHON), whose
// exporter writes the files, and MobileNetV3-Small's weights (npm run dependency --
// mobilenet-v3-small); "vulkan" and "cuda" need Node 26.9 or later.

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../../datasets/files.mjs";
import { isDownloaded } from "../../../datasets/index.mjs";
import gw from "../../../src/index.js";
import { findPython } from "../../helpers/python.js";
import { imageSample } from "./networks.mjs";
import { predictionTime, stepTime } from "./timing.mjs";

const GPUS = new Set(["webgpu", "vulkan", "cuda"]);
const REFERENCE = fileURLToPath(new URL("zoo_fine_tuning_reference.py", import.meta.url));
const SIZE = 224;
const CLASSES = 100;
const BATCH = { "gpu": 128, "cpu": 8 };
// SGD with momentum as the zoo's fine-tuning trains (tests/zoo/fine-tuning.test.js): the whole
// network at a tenth of the frozen run's rate, at which PyTorch's run in bfloat16 diverges.
const RATES = { "frozen": { "learningRate": 0.01, "momentum": 0.9 }, "whole": { "learningRate": 0.001, "momentum": 0.9 } };
const MODES = ["frozen", "whole"];

function parse(argv) {
    const options = {
        "backends": ["wasm", "webgpu", "vulkan", "cuda"], "precisions": ["float32", "bfloat16"], "batches": 20, "runs": 3,
        "warmUp": 8, "threads": 8, "frameworks": ["gradweaver", "pytorch"], "json": null
    };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (["--backends", "--precisions", "--frameworks"].includes(arg)) {
            options[arg.slice(2)] = (argv[++index] ?? "").split(",").filter((each) => each !== "");
        } else if (["--batches", "--runs", "--threads", "--warm-up"].includes(arg)) {
            options[arg === "--warm-up" ? "warmUp" : arg.slice(2)] = Number(argv[++index]);
        } else if (arg === "--json") {
            options.json = argv[++index];
        } else {
            throw new Error(`Unknown option ${arg}. See the comment at the top of this file.`);
        }
    }
    return options;
}

const placeOf = (row) => (row.framework === "pytorch" ? `PyTorch on ${row.device}` : `"${row.backend}"`);
// A step's ms: by fit(), and (GradWeaver's) as a loop with its batch on the device.
const stepsOf = (row, mode) => `${row[mode].toFixed(2).padStart(8)} ms${row.onDevice ? ` (on the device ${row.onDevice[mode].toFixed(2).padStart(7)})` : ""}`;
const lineOf = (row) => (row.error
    ? `  ${row.precision} on ${placeOf(row)}: ${row.error}`
    : `  ${row.precision.padEnd(8)} ${placeOf(row).padEnd(16)} batch ${String(row.batch).padStart(3)}: a step frozen ${stepsOf(row, "frozen")}, whole ${stepsOf(row, "whole")}, a prediction ${row.prediction.toFixed(2)} ms`);

// The network's two files, written by PyTorch's exporter: { folded, unfolded }.
function exported(python, weights) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-fine-tuning-"));
    try {
        const run = spawnSync(python, [REFERENCE, "export", weights, String(SIZE), folder], { "encoding": "utf8", "windowsHide": true, "timeout": 600000, "env": { ...process.env, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8" } });
        if (run.status !== 0) {
            throw new Error(`PyTorch's export failed (${run.error?.message ?? `status ${run.status}`}): ${run.stderr.trim().split("\n").slice(-3).join(" ")}`);
        }
        const bytes = (name) => new Uint8Array(readFileSync(join(folder, name)));
        return { "folded": bytes("model.onnx"), "unfolded": bytes("model-unfolded.onnx") };
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// A model of the network of `files` nested for `mode` under a new Dense layer, on `resource`: the
// held model, imported on the host, is disposed once the model holds its weights.
async function fineTuned(files, mode, resource, precision) {
    const held = await gw.model.import(mode === "frozen" ? files.folded : files.unfolded, { "channels": "last" });
    try {
        const pooled = held.summary().layers.find(({ outputShapes }) => outputShapes.length === 1 && outputShapes[0].length === 2).name;
        const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 3] });
        const options = mode === "frozen" ? { "trainable": false } : { "trainable": true, "training": false };
        const nested = new gw.layers.Nested({ "name": "backbone", "model": held, "outputs": [pooled], ...options }).connect(input);
        return await gw.model.create({
            "inputs": [input], "outputs": [new gw.layers.Dense({ "name": "head", "units": CLASSES }).connect(nested)], "resources": [resource],
            "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ ...RATES[mode], "form": "pytorch" }),
            "compile": precision === "float32" ? {} : { precision }
        });
    } finally {
        await held.dispose();
    }
}

// The ms of a training step of `model` as a loop of one's own, its batch kept on `resource`: the least
// of `runs` of `batches` steps in a row after `warmUp` s of them (a frozen fit() leaves a GPU slow).
async function stepOnDevice(model, batch, resource, { batches, runs, warmUp }) {
    const host = [
        new gw.data.Tensor(Float32Array.from({ "length": batch * SIZE * SIZE * 3 }, (_, k) => Math.sin(k * 0.37)), [batch, SIZE, SIZE, 3]),
        new gw.data.Tensor(Int32Array.from({ "length": batch }, (_, k) => k % CLASSES), [batch], { "dtype": "int32" })
    ];
    const inputs = await Promise.all(host.map((tensor) => tensor.to(resource)));
    host.forEach((tensor) => tensor.dispose());
    const step = new gw.ops.Computation({
        "models": [model],
        "call": (ops, x, y) => {
            const loss = ops.loss(model, ops.predict(model, x, { "training": true }), y);
            ops.update(model, ops.gradients(loss, ops.weights(model)));
            return loss;
        }
    });
    const inARow = async (count) => {
        const start = performance.now();
        for (let index = 0; index < count; index++) {
            const loss = await step.run(inputs);
            await (index === count - 1 ? loss.data() : null);
            loss.dispose();
        }
        return (performance.now() - start) / count;
    };
    try {
        for (const start = performance.now(); performance.now() - start < warmUp * 1000;) {
            await inARow(5);
        }
        const times = [];
        for (let run = 0; run < runs; run++) {
            times.push(await inARow(batches));
        }
        return Math.min(...times);
    } finally {
        step.dispose();
        inputs.forEach((tensor) => tensor.dispose());
    }
}

// GradWeaver's rows: on each backend here, in the precisions it is timed in there.
async function gradweaverRows(options, files) {
    const network = { "sample": (library) => imageSample(library, [SIZE, SIZE, 3], CLASSES) };
    const rows = [];
    for (const backend of options.backends) {
        if (!(await gw.backend.isAvailable(backend))) {
            console.log(`  "${backend}": not available here`);
            continue;
        }
        const gpu = GPUS.has(backend);
        const resource = await gw.backend.addResource({ backend, "options": gpu ? {} : { "threads": options.threads } });
        for (const precision of options.precisions.filter((each) => gpu || each === "float32")) {
            const batch = gpu ? BATCH.gpu : BATCH.cpu;
            const row = { "framework": "gradweaver", "version": gw.version, backend, precision, batch, "onDevice": {} };
            try {
                for (const mode of MODES) {
                    const model = await fineTuned(files, mode, resource, precision);
                    try {
                        row[mode] = await stepTime(model, network, batch, { "batches": options.batches, "runs": options.runs, "warmUp": options.warmUp * 1000 });
                        row.onDevice[mode] = await stepOnDevice(model, batch, resource, options);
                        if (mode === "frozen") {
                            row.prediction = await predictionTime(model, network, batch, resource, backend);
                        }
                    } finally {
                        await model.dispose();
                    }
                }
            } catch (error) {
                row.error = `${error.name}: ${String(error.message).split("\n")[0]}`;
            }
            rows.push(row);
            console.log(lineOf(row));
        }
        await gw.backend.removeResource(resource);
    }
    return rows;
}

// PyTorch's rows: on CUDA where a GPU backend is timed, on the CPU in float32 where a CPU one is.
function pytorchRows(options, python, weights) {
    const gpu = options.backends.some((backend) => GPUS.has(backend));
    const cpu = options.backends.some((backend) => !GPUS.has(backend));
    const cases = [
        ...(gpu ? options.precisions.map((precision) => ({ "device": "cuda", precision })) : []),
        ...(cpu && options.precisions.includes("float32") ? [{ "device": "cpu", "precision": "float32" }] : [])
    ];
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-fine-tuning-bench-"));
    try {
        const spec = { weights, "classes": CLASSES, "size": SIZE, "batch": BATCH.gpu, "cpuBatch": BATCH.cpu, "rates": RATES, cases, "threads": options.threads, "steps": options.batches, "runs": options.runs };
        writeFileSync(join(folder, "spec.json"), JSON.stringify(spec));
        const run = spawnSync(python, [REFERENCE, "time", join(folder, "spec.json")], { "encoding": "utf8", "windowsHide": true, "timeout": 3600000, "env": { ...process.env, "PYTHONDONTWRITEBYTECODE": "1" } });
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

// GradWeaver's rows beside PyTorch's on the same kind of device: how many times as long PyTorch takes.
function comparisons(rows) {
    const pytorch = (row) => rows.find((other) => other.framework === "pytorch" && !other.error && other.precision === row.precision && other.device === (GPUS.has(row.backend) ? "cuda" : "cpu"));
    return rows.filter((row) => row.framework === "gradweaver" && !row.error).map((row) => {
        const other = pytorch(row);
        const times = (key) => (other[key] / row[key]).toFixed(2);
        const onDevice = (mode) => (other[mode] / row.onDevice[mode]).toFixed(2);
        return other === undefined ? null : `  ${row.precision.padEnd(8)} ${placeOf(row).padEnd(10)} beside ${placeOf(other)}: a step frozen ${times("frozen")} times (on the device ${onDevice("frozen")}), whole ${times("whole")} times (${onDevice("whole")}), a prediction ${times("prediction")} times`;
    }).filter((line) => line !== null);
}

const options = parse(process.argv.slice(2));
const { python, problem } = findPython(["torch", "torchvision", "onnx"], "pytorch");
if (problem) {
    throw new Error(`PyTorch writes the network's ONNX files: ${problem}`);
}
if (!(await isDownloaded("mobilenet-v3-small"))) {
    throw new Error("MobileNetV3-Small's weights are not downloaded: npm run dependency -- mobilenet-v3-small");
}
const weights = fileURLToPath(urlOf("mobilenet-v3-small", "mobilenet_v3_small-047dcff4.pth"));
console.log(`MobileNetV3-Small's ImageNet network through ONNX, nested under a new layer of ${CLASSES} scores, on ${SIZE} x ${SIZE} images`);
const files = exported(python, weights);
const rows = [];
if (options.frameworks.includes("gradweaver")) {
    console.log("\nGradWeaver:");
    rows.push(...await gradweaverRows(options, files));
}
if (options.frameworks.includes("pytorch")) {
    console.log("\nPyTorch:");
    rows.push(...pytorchRows(options, python, weights));
}
const beside = comparisons(rows);
if (beside.length > 0) {
    console.log("\nHow many times as long PyTorch takes:");
    beside.forEach((line) => console.log(line));
}
if (options.json) {
    writeFileSync(options.json, `${JSON.stringify({ "date": new Date().toISOString(), "options": { ...options, "json": undefined }, "results": rows }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
