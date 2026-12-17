// The other frameworks that compare.mjs measures GradWeaver against: PyTorch and TensorFlow in
// Python (reference.py) and TensorFlow.js (tfjs.mjs), each run in a process of its own on a
// benchmark that this module writes into a folder: spec.json, and the training and test samples
// as raw little-endian arrays (trainX, trainY, testX, testY). Each prints a line of JSON per
// framework and device it measured, or could not.

import { spawn } from "node:child_process";
import { writeFile } from "node:fs/promises";
import path from "node:path";
import { findPython } from "../../helpers/python.js";

const HERE = import.meta.dirname;
const NAMES = { "pytorch": "PyTorch", "tensorflow": "TensorFlow", "tfjs": "TensorFlow.js" };
// What each framework needs: the modules of its Python, or the packages of its Node.
const PYTHON_MODULES = { "pytorch": ["numpy", "torch"], "tensorflow": ["numpy", "tensorflow", "keras"] };

/**
 * Which of `frameworks` ("pytorch", "tensorflow", "tfjs") can run here; none is a dependency, so
 * compare.mjs measures those it finds and skips the others. Returns `{ found, missing }`:
 * `found` maps each framework found to the Python it runs in (null for TensorFlow.js), and
 * `missing` holds `[name, reason]` for the others.
 */
export function findFrameworks(frameworks) {
    const found = {};
    const missing = [];
    for (const framework of frameworks) {
        if (framework === "tfjs") {
            try {
                import.meta.resolve("@tensorflow/tfjs");
                found.tfjs = null;
            } catch {
                missing.push([NAMES.tfjs, "@tensorflow/tfjs is not installed (npm install --no-save @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu)"]);
            }
            continue;
        }
        const { python, problem } = findPython(PYTHON_MODULES[framework], framework);
        if (python) {
            found[framework] = python;
        } else {
            missing.push([NAMES[framework], problem]);
        }
    }
    return { found, missing };
}

// The samples of a part (the training or test samples) as two arrays: x, and y as GradWeaver
// trains on it: one-hot rows (float32) for classes, values (float32) for a regression, and the next
// characters (int32) for tokens.
function arraysOf(samples, part) {
    const { shape, kind } = samples;
    const size = shape.reduce((a, b) => a * b, 1);
    const x = kind === "tokens" ? new Int32Array(part.length * size) : new Float32Array(part.length * size);
    part.forEach((sample, index) => x.set(sample.x, index * size));
    const width = part[0].y.length;
    const y = kind === "tokens" ? new Int32Array(part.length * width) : new Float32Array(part.length * width);
    part.forEach((sample, index) => y.set(sample.y, index * width));
    return [[x, [part.length, ...shape]], [y, kind === "tokens" ? [part.length, ...shape] : [part.length, width]]];
}

/**
 * Writes a benchmark into `folder` (which exists): its description and the samples it trains on
 * (`train`, the samples of all its steps) and is tested on.
 */
export async function writeBenchmark(folder, { name, benchmark, samples, train, steps, warmup, runs }) {
    const arrays = {};
    const parts = [["train", train], ["test", samples.test]];
    for (const [part, values] of parts) {
        const [[x, xShape], [y, yShape]] = arraysOf(samples, values);
        for (const [suffix, array, shape] of [["X", x, xShape], ["Y", y, yShape]]) {
            arrays[`${part}${suffix}`] = { "dtype": array instanceof Int32Array ? "int32" : "float32", shape };
            await writeFile(path.join(folder, `${part}${suffix}.bin`), new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
        }
    }
    const spec = { name, benchmark, "kind": samples.kind, "shape": samples.shape, "outputs": samples.outputs, steps, warmup, runs, arrays };
    await writeFile(path.join(folder, "spec.json"), `${JSON.stringify(spec, null, 4)}\n`);
}

// Runs a command and resolves to the JSON lines it printed (and its last lines of errors, if it
// failed before printing any). inference.mjs runs its frameworks with it too.
export function linesOf(command, args) {
    return new Promise((resolve) => {
        // PYTHONDONTWRITEBYTECODE: no __pycache__ next to the scripts.
        const child = spawn(command, args, { "stdio": ["ignore", "pipe", "pipe"], "windowsHide": true, "env": { ...process.env, "PYTHONDONTWRITEBYTECODE": "1" } });
        let output = "";
        let errors = "";
        child.stdout.on("data", (chunk) => {
            output += chunk;
        });
        child.stderr.on("data", (chunk) => {
            errors += chunk;
        });
        const finish = (problem) => {
            const lines = output.split(/\r?\n/).filter((line) => line.startsWith("{")).map((line) => JSON.parse(line));
            resolve({ lines, "problem": lines.length > 0 ? null : (problem ?? errors.trim().split(/\r?\n/).slice(-3).join(" | ")) });
        };
        child.on("error", (error) => finish(error.message));
        child.on("close", () => finish(null));
    });
}

/**
 * Measures a benchmark written into `folder` in PyTorch and TensorFlow, each with the Python that
 * `pythons` names for it (`findFrameworks()`'s `found`: { pytorch, tensorflow }, either left out);
 * `devices` ("cpu", "gpu") choose. Each framework runs in a process of its own, and TensorFlow on
 * one CPU thread in one more: its threads cannot change once it has started. Resolves to the
 * result lines.
 */
export async function measurePython(folder, pythons, devices) {
    const frameworks = ["pytorch", "tensorflow"].filter((framework) => pythons[framework]);
    const runs = frameworks.map((framework) => [framework, devices, []]);
    if (frameworks.includes("tensorflow") && devices.includes("cpu")) {
        runs.push(["tensorflow", ["cpu"], ["--threads", "1"]]);
    }
    const results = [];
    for (const [framework, wanted, extra] of runs) {
        const python = pythons[framework];
        const { lines, problem } = await linesOf(python, [path.join(HERE, "reference.py"), folder, "--frameworks", framework, "--devices", wanted.join(","), ...extra]);
        results.push(...(problem === null ? lines : [{ "framework": NAMES[framework], "error": `could not run ${python}: ${problem}` }]));
    }
    return results;
}

// Measures a benchmark written into `folder` in TensorFlow.js (tfjs.mjs), on `devices`.
export async function measureTfjs(folder, devices) {
    const { lines, problem } = await linesOf(process.execPath, [path.join(HERE, "tfjs.mjs"), folder, "--devices", devices.join(",")]);
    return problem === null ? lines : [{ "framework": "TensorFlow.js", "error": problem }];
}
