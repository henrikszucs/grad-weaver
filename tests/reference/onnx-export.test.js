// export({ format: "onnx" }) against ONNX's own tools: every model here passes onnx.checker's full
// check, and ONNX Runtime computes what predict() does, within float32 precision: a Dense layer with
// every built-in activation, the convolutions (strided, dilated, grouped, depthwise, separable, 1-D,
// 3-D, transposed), the pools, global pooling, batch and layer normalization, dropout, a softmax
// output, resizing with every filter, padding, the recurrent layers, attention, an embedding; and
// indexMax, as ScatterElements with the reduction "max", which our import does not read back.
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
import { ONNX_CASES } from "../helpers/onnx-cases.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["onnx", "onnxruntime", "numpy"], "pytorch");
const skip = problem === null ? false : "no Python with onnx and onnxruntime: pip install onnx onnxruntime into .venvs/pytorch/ (tests/bench/README.md)";

const L = gw.layers;

// The largest of the slices along the last axis that a list names (-1 names none; every place is
// named), of floats, bools and integers, as floats side by side. Not among ONNX_CASES, which
// tests/unit/model/onnx-import.test.js reads back: ScatterElements "max" is not imported.
class Largest extends L.Layer {
    call([x], ops) {
        const largest = (value) => ops.cast(ops.indexMax(value, ops.constant([1, 0, 1, -1, 2, 0], [6], "int32"), -1, 3), "float32");
        return ops.concat([largest(ops.sin(x)), largest(ops.greater(x, 0)), largest(ops.cast(ops.floor(ops.mul(x, 3)), "int32"))], -1);
    }
}
const CASES = { ...ONNX_CASES, "index-max": [[4, 6], (x) => new Largest().connect(x)] };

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
