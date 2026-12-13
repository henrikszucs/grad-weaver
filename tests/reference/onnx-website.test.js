// The website's speed demo writes its networks as ONNX files in the page, for ONNX Runtime Web
// (docs/website/js/demos/speed-onnx.js): each of its models, with its starting weights, must pass
// ONNX's own checker and compute in ONNX Runtime what GradWeaver computes, within float32
// precision. Skipped where no Python has onnx and onnxruntime, which only the benchmarks install
// (tests/bench/README.md), not CI: a plain skip, not one that GRADWEAVER_STRICT fails.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { onnxModel } from "../../docs/website/js/demos/speed-onnx.js";
import { MODELS, samplesOf, startingWeights } from "../../docs/website/js/demos/speed-runs.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["onnx", "onnxruntime", "numpy"], "pytorch");
const skip = problem === null ? false : "no Python with onnx and onnxruntime: pip install onnx onnxruntime into .venvs/pytorch/ (tests/bench/README.md)";

const BATCH = 4;

// Checks <name>.onnx fully and prints its scores of <name>.bin (float32, [BATCH, ...shape]).
const SCRIPT = `import json, sys
import numpy as np, onnx, onnxruntime
folder, name, shape = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
onnx.checker.check_model(onnx.load(f"{folder}/{name}.onnx"), full_check=True)
x = np.fromfile(f"{folder}/{name}.bin", dtype=np.float32).reshape(shape)
session = onnxruntime.InferenceSession(f"{folder}/{name}.onnx", providers=["CPUExecutionProvider"])
print(json.dumps(session.run(["scores"], {"x": x})[0].ravel().tolist()))
`;

// GradWeaver's scores of a demo model with these weights.
async function gradweaverScores(model, weights, x) {
    const L = gw.layers;
    const input = new L.Input({ "shape": model.shape });
    let last = input;
    for (const filters of model.filters ?? []) {
        last = new L.MaxPooling2D().connect(new L.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(last));
    }
    if (model.filters) {
        last = new L.Flatten().connect(last);
    }
    for (const units of model.hidden) {
        last = new L.Dense({ units, "activation": "relu" }).connect(last);
    }
    const output = new L.Dense({ "units": model.outputs }).connect(last);
    const net = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }) });
    try {
        const names = net.summary().layers.flatMap((layer) => layer.weights.map((weight) => weight.name));
        const tensors = Object.fromEntries(names.map((name, index) => [name, new gw.data.Tensor(weights[index].values, weights[index].shape)]));
        await net.setWeights(tensors, { "strict": true });
        Object.values(tensors).forEach((tensor) => tensor.dispose());
        const scores = await net.predict(new gw.data.Tensor(x, [BATCH, ...model.shape]));
        const values = Array.from(await scores.data());
        scores.dispose();
        return values;
    } finally {
        await net.dispose();
    }
}

test("the speed demo's ONNX files pass ONNX's checker and compute GradWeaver's scores in ONNX Runtime", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-"));
    try {
        writeFileSync(join(folder, "run.py"), SCRIPT);
        for (const [name, model] of Object.entries(MODELS)) {
            const weights = startingWeights(model);
            const { x } = samplesOf(model, BATCH, 3);
            writeFileSync(join(folder, `${name}.onnx`), onnxModel(model, weights));
            writeFileSync(join(folder, `${name}.bin`), new Uint8Array(x.buffer));
            const run = spawnSync(PYTHON, [join(folder, "run.py"), folder, name, JSON.stringify([BATCH, ...model.shape])], { "encoding": "utf8", "timeout": 120000 });
            assert.equal(run.status, 0, `${name}: ${run.stderr}`);
            const scores = JSON.parse(run.stdout);
            assert.equal(scores.length, BATCH * model.outputs, name);
            assertClose(scores, await gradweaverScores(model, weights, x), 1e-5);
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
