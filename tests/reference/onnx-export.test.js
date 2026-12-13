// export({ format: "onnx" }) against ONNX's own tools: every model here passes onnx.checker's full
// check, and ONNX Runtime computes what predict() does, within float32 precision: a Dense layer with
// every built-in activation, the convolutions (strided, dilated, grouped, depthwise, separable, 1-D,
// 3-D), the pools, global pooling, batch and layer normalization, dropout, a softmax output.
// Skipped where no Python has onnx and onnxruntime, which only the benchmarks install
// (tests/bench/README.md), not CI: a plain skip, not one that GRADWEAVER_STRICT fails.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["onnx", "onnxruntime", "numpy"], "pytorch");
const skip = problem === null ? false : "no Python with onnx and onnxruntime: pip install onnx onnxruntime into .venvs/pytorch/ (tests/bench/README.md)";

const L = gw.layers;
const ACTIVATIONS = ["linear", "relu", "sigmoid", "softmax", "tanh", "gelu", "silu", "leakyRelu", "geluExact", "elu", "selu", "softplus", "softsign", "hardSigmoid", "hardSilu", "mish", "exp"];

// name -> [input shape, the layers on the input].
const CASES = {
    ...Object.fromEntries(ACTIVATIONS.map((activation) => [`dense-${activation}`, [[6], (x) => new L.Dense({ "units": 4, activation }).connect(x)]])),
    "conv-strided": [[9, 9, 3], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "strides": 2 }).connect(x)],
    "conv-dilated-same": [[9, 9, 3], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "dilationRate": 2, "padding": "same", "activation": "relu" }).connect(x)],
    "conv-groups": [[8, 8, 4], (x) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "groups": 2, "padding": "same" }).connect(x)],
    "depthwise": [[8, 8, 3], (x) => new L.DepthwiseConv2D({ "kernelSize": 3, "padding": "same" }).connect(x)],
    "separable": [[8, 8, 3], (x) => new L.SeparableConv2D({ "filters": 5, "kernelSize": 3 }).connect(x)],
    "conv1d": [[10, 3], (x) => new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "same" }).connect(x)],
    "conv3d": [[4, 6, 6, 2], (x) => new L.Conv3D({ "filters": 3, "kernelSize": 3 }).connect(x)],
    "pools": [[8, 8, 3], (x) => new L.AveragePooling2D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(new L.MaxPooling2D({ "poolSize": 2, "padding": "same" }).connect(x))],
    "pool1d": [[9, 3], (x) => new L.MaxPooling1D({ "poolSize": 2 }).connect(x)],
    "global": [[6, 6, 3], (x) => new L.GlobalAveragePooling2D().connect(x)],
    "batchnorm": [[6, 6, 3], (x) => new L.BatchNormalization().connect(x)],
    "layernorm": [[5, 4], (x) => new L.LayerNormalization().connect(x)],
    "dropout": [[6], (x) => new L.Dense({ "units": 3 }).connect(new L.Dropout({ "rate": 0.5 }).connect(x))],
    "cnn": [[8, 8, 2], (x) => new L.Dense({ "units": 3, "activation": "softmax" }).connect(new L.Flatten().connect(new L.MaxPooling2D().connect(new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(x))))]
};

const SCRIPT = `import json, sys
import numpy as np, onnx, onnxruntime
folder = sys.argv[1]
results = {}
for name, case in json.load(open(folder + "/cases.json")).items():
    path = f"{folder}/{name}/model.onnx"
    onnx.checker.check_model(onnx.load(path), full_check=True)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.fromfile(f"{folder}/{name}/x.bin", dtype=np.float32).reshape(case["shape"])
    results[name] = session.run(None, {session.get_inputs()[0].name: x})[0].ravel().tolist()
print(json.dumps(results))
`;

test("exported models pass onnx.checker, and ONNX Runtime computes what predict() does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-"));
    try {
        const expected = {};
        for (const [name, [shape, make]] of Object.entries(CASES)) {
            const input = new L.Input({ shape });
            const model = await gw.model.create({ "inputs": [input], "outputs": [make(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
            const chunks = [];
            await model.export((chunk) => chunks.push(chunk), { "format": "onnx" });
            mkdirSync(join(folder, name));
            writeFileSync(join(folder, name, "model.onnx"), new Uint8Array(chunks.flatMap((chunk) => [...chunk])));
            const values = Float32Array.from({ "length": 2 * shape.reduce((a, b) => a * b, 1) }, (_, index) => 2 * Math.sin(index * 0.37));
            writeFileSync(join(folder, name, "x.bin"), new Uint8Array(values.buffer));
            const x = new gw.data.Tensor(values, [2, ...shape]);
            const y = await model.predict(x);
            expected[name] = { "shape": [2, ...shape], "y": Array.from(await y.data()) };
            [x, y].forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
        writeFileSync(join(folder, "cases.json"), JSON.stringify(expected));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), folder], { "encoding": "utf8", "timeout": 300000 });
        assert.equal(run.status, 0, run.stderr);
        const results = JSON.parse(run.stdout);
        for (const [name, { y }] of Object.entries(expected)) {
            y.forEach((value, index) => {
                const got = results[name][index];
                assert.ok(Math.abs(got - value) <= 1e-5 + 1e-4 * Math.abs(value), `${name}[${index}]: ONNX Runtime gives ${got}, predict() ${value}`);
            });
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
