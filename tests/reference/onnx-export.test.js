// export({ format: "onnx" }) against ONNX's own tools: every model here passes onnx.checker's full
// check, and ONNX Runtime computes what predict() does, within float32 precision: a Dense layer with
// every built-in activation, the convolutions (strided, dilated, grouped, depthwise, separable, 1-D,
// 3-D, transposed), the pools, global pooling, batch and layer normalization, dropout, a softmax
// output, resizing with every filter, padding, the recurrent layers, attention, an embedding.
// Skipped where no Python has onnx and onnxruntime, which only the benchmarks install
// (tests/bench/README.md), not CI: a plain skip, not one that GRADWEAVER_STRICT fails.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { saveParts } from "../../src/model/build/index.js";
import { INTERNALS } from "../../src/model/model.js";
import { writeOnnx } from "../../src/model/onnx/export/index.js";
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
    "transpose-conv": [[5, 5, 2], (x) => new L.Conv2DTranspose({ "filters": 3, "kernelSize": 3, "strides": 2, "padding": "same" }).connect(x)],
    "transpose-valid": [[4, 4, 2], (x) => new L.Conv2DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2 }).connect(x)],
    "resize-linear": [[4, 6, 2], (x) => new L.Resize({ "size": [7, 9] }).connect(x)],
    "resize-lanczos": [[6, 6, 2], (x) => new L.Resize({ "size": [3, 4], "method": "lanczos3" }).connect(x)],
    "resize-area": [[6, 6, 1], (x) => new L.Resize({ "size": [4, 4], "method": "area" }).connect(x)],
    "resize-nearest": [[3, 3, 2], (x) => new L.Resize({ "scale": 2, "method": "nearest" }).connect(x)],
    "padding": [[4, 4, 2], (x) => new L.ZeroPadding2D({ "padding": [[1, 0], [0, 2]] }).connect(x)],
    "lstm": [[5, 3], (x) => new L.LSTM({ "units": 4 }).connect(x)],
    "gru": [[5, 3], (x) => new L.GRU({ "units": 4, "returnSequences": true }).connect(x)],
    "rnn-bidirectional": [[5, 3], (x) => new L.Bidirectional({ "layer": new L.SimpleRNN({ "units": 2 }) }).connect(x)],
    "attention": [[6, 8], (x) => new L.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true }).connect(x)],
    "embedding": [[5], (x) => new L.Dense({ "units": 3 }).connect(new L.Embedding({ "inputDim": 7, "outputDim": 4 }).connect(x)), "int32"],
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
    x = np.fromfile(f"{folder}/{name}/x.bin", dtype=np.int32 if case["dtype"] == "int32" else np.float32).reshape(case["shape"])
    results[name] = session.run(None, {session.get_inputs()[0].name: x})[0].ravel().tolist()
print(json.dumps(results))
`;

test("exported models pass onnx.checker, and ONNX Runtime computes what predict() does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-"));
    try {
        const expected = {};
        for (const [name, [shape, make, dtype = "float32"]] of Object.entries(CASES)) {
            const input = new L.Input({ shape, dtype });
            const model = await gw.model.create({ "inputs": [input], "outputs": [make(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
            const chunks = [];
            await model.export((chunk) => chunks.push(chunk), { "format": "onnx" });
            mkdirSync(join(folder, name));
            writeFileSync(join(folder, name, "model.onnx"), new Uint8Array(chunks.flatMap((chunk) => [...chunk])));
            // Tokens of 0 to 8, two of which name no row of the embedding's 7 (zeros, in both).
            const count = 2 * shape.reduce((a, b) => a * b, 1);
            const values = dtype === "int32" ? Int32Array.from({ "length": count }, (_, index) => (index * 5) % 9) : Float32Array.from({ "length": count }, (_, index) => 2 * Math.sin(index * 0.37));
            writeFileSync(join(folder, name, "x.bin"), new Uint8Array(values.buffer));
            const x = new gw.data.Tensor(values, [2, ...shape], { dtype });
            const y = await model.predict(x);
            expected[name] = { "shape": [2, ...shape], dtype, "y": Array.from(await y.data()) };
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

const QUANTIZED = `import json, sys
import numpy as np, onnx, onnxruntime
folder = sys.argv[1]
x = np.fromfile(folder + "/x.bin", dtype=np.float32).reshape(2, 8)
results = {}
for name in json.load(open(folder + "/names.json")):
    path = f"{folder}/{name}/model.onnx"
    onnx.checker.check_model(path, full_check=True)
    for level in ["basic", "all"]:
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC if level == "basic" else onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        results[f"{name}:{level}"] = session.run(None, {session.get_inputs()[0].name: x})[0].ravel().tolist()
print(json.dumps(results))
`;

test("quantized weights, int8 and int4, and external data run in ONNX Runtime as the model does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-"));
    try {
        const input = new L.Input({ "shape": [8] });
        const output = new L.Dense({ "units": 3 }).connect(new L.Dense({ "units": 16, "activation": "relu" }).connect(input));
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        const values = Float32Array.from({ "length": 16 }, (_, index) => Math.cos(index));
        writeFileSync(join(folder, "x.bin"), new Uint8Array(values.buffer));
        const predicted = async (each) => {
            const x = new gw.data.Tensor(values, [2, 8]);
            const y = await each.predict(x);
            const result = Array.from(await y.data());
            [x, y].forEach((tensor) => tensor.dispose());
            return result;
        };
        const expected = {};
        for (const [name, options] of [["int8", { "quantize": "int8" }], ["int4", { "quantize": "int4" }], ["int4-widened", { "quantize": "int4", "opset": 18 }]]) {
            mkdirSync(join(folder, name));
            const chunks = [];
            await model.export((chunk) => chunks.push(chunk), { "format": "onnx", ...options });
            writeFileSync(join(folder, name, "model.onnx"), new Uint8Array(chunks.flatMap((chunk) => [...chunk])));
            // What the same quantized model computes here: its own file, quantized, imported.
            const own = [];
            await model.export((chunk) => own.push(chunk), { "quantize": options.quantize });
            const quantized = await gw.model.import(new Uint8Array(own.flatMap((chunk) => [...chunk])));
            expected[name] = await predicted(quantized);
            await quantized.dispose();
        }
        // External data, as a model past 2 GB has it: here with a limit of 16 bytes.
        mkdirSync(join(folder, "external"));
        const { built, runner } = model[INTERNALS]();
        const saved = saveParts(built);
        const entries = saved.graph.variables.map(({ name }) => ({ name, "values": () => runner.variables.hostData(name) }));
        for await (const { file, chunk } of writeOnnx({ ...saved, entries }, { "limit": 16 })) {
            writeFileSync(join(folder, "external", file), chunk, { "flag": "a" });
        }
        expected.external = await predicted(model);
        writeFileSync(join(folder, "names.json"), JSON.stringify(Object.keys(expected)));
        writeFileSync(join(folder, "run.py"), QUANTIZED);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), folder], { "encoding": "utf8", "timeout": 300000 });
        assert.equal(run.status, 0, run.stderr);
        const results = JSON.parse(run.stdout);
        for (const [name, y] of Object.entries(expected)) {
            // ONNX Runtime's basic optimizations compute the file exactly; its default (all) runs a
            // DequantizeLinear and MatMul as integer kernels of its own, which approximate.
            y.forEach((value, index) => {
                assert.ok(Math.abs(results[`${name}:basic`][index] - value) <= 1e-5 + 1e-4 * Math.abs(value), `${name}[${index}] at the basic level`);
                assert.ok(Math.abs(results[`${name}:all`][index] - value) <= 1e-2 + 1e-2 * Math.abs(value), `${name}[${index}] at every level`);
            });
        }
        await model.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
