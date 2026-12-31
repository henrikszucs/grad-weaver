// The PyTorch side of a model of the zoo (python/zoo.py), in a process of its own: it is given a
// folder with spec.json and the arrays of the batches as raw little-endian values, and writes there
// the starting weights, each run's changes in the training step and results.json, which this
// module reads back; runScript(), the same for another script of python/ (fine_tuning.py). The
// Python is .venvs/pytorch/'s (npm run dependency), or GRADWEAVER_PYTHON (helpers/python.js).

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { findPython } from "../../helpers/python.js";

const SCRIPT = fileURLToPath(new URL("../python/zoo.py", import.meta.url));

/** The Python of the zoo, { python, problem }: `problem` says why the zoo skips, or is null. */
export const PYTORCH = findPython(["torch", "torchvision", "safetensors", "transformers"], "pytorch");

const DTYPES = new Map([[Float32Array, "float32"], [Float64Array, "float64"], [Int32Array, "int32"]]);

// The float64 values of a file of them, one after another (little-endian, as this machine's).
function float64sOf(file) {
    const bytes = readFileSync(file);
    const values = new Float64Array(bytes.byteLength / 8);
    new Uint8Array(values.buffer).set(bytes);
    return values;
}

/**
 * Runs `script` (a file of python/) on a folder of `spec` (spec.json) and `arrays`, { name: {
 * values, shape } } (each <name>.bin, with its dtype and shape in spec.json's `arrays`), and gives
 * what `read(folder, results)` makes of what it wrote there, results.json read, before the folder
 * is removed.
 */
export function runScript(script, spec, arrays, read) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-zoo-"));
    try {
        const shapes = {};
        for (const [name, { values, shape }] of Object.entries(arrays)) {
            writeFileSync(join(folder, `${name}.bin`), new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
            shapes[name] = { "dtype": DTYPES.get(values.constructor), shape };
        }
        writeFileSync(join(folder, "spec.json"), JSON.stringify({ ...spec, "arrays": shapes }));
        // PYTHONDONTWRITEBYTECODE: no __pycache__ next to the scripts; PYTHONIOENCODING: what
        // PyTorch's exporter prints (an emoji) is written on Windows too; HF_HUB_OFFLINE:
        // transformers reads the files given and downloads nothing.
        const env = { ...process.env, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1" };
        const run = spawnSync(PYTORCH.python, [script, folder], { "encoding": "utf8", "timeout": 900000, "windowsHide": true, "maxBuffer": 64 * 1024 * 1024, env });
        if (run.status !== 0) {
            // The exception, the last line Python writes, first: a report cut short (CI's
            // annotations keep 4 KB) still says what went wrong.
            const exception = (run.stderr ?? "").trim().split("\n").at(-1);
            throw new Error(`PyTorch's side failed (${run.error?.message ?? `status ${run.status}`}): ${exception}\n${run.stderr}`);
        }
        return read(folder, JSON.parse(readFileSync(join(folder, "results.json"), "utf8")));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

/**
 * Runs the PyTorch side on `spec` (python/zoo.py says what it holds) and `arrays`, { name: { values,
 * shape } }. Gives { results, initial, steps, onnx }: results.json, each run's predictions (and a
 * language model's scores along a text, `decoded`, and the images' `gradient`) read from their
 * file (a Float64Array); the
 * starting weights, a safetensors file's bytes; each run's
 * changes in the training step, a safetensors file's bytes by the run's name; and with
 * `spec.onnx` the model's ONNX files' bytes, { folded, unfolded }: as the exporter writes it by
 * default, and with optimize=False (else null).
 */
export function runPyTorch(spec, arrays) {
    return runScript(SCRIPT, spec, arrays, (folder, results) => {
        for (const run of results.runs) {
            run.predictions = float64sOf(join(folder, run.predictions));
            run.gradient = run.gradient && float64sOf(join(folder, run.gradient));
            run.decoded = run.decoded && float64sOf(join(folder, run.decoded));
        }
        const bytes = (file) => new Uint8Array(readFileSync(join(folder, file)));
        const steps = Object.fromEntries(results.runs.map(({ name, step }) => [name, bytes(step.file)]));
        const onnx = spec.onnx ? { "folded": bytes("model.onnx"), "unfolded": bytes("model-unfolded.onnx") } : null;
        return { results, "initial": bytes("initial.safetensors"), steps, onnx };
    });
}
