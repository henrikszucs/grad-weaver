// export({ format: "keras" }) against Keras: models of ours (convolutions of every kind and the
// pools; an embedding, causal attention, layer normalization and the recurrent layers, one of them
// bidirectional; merging layers with a shared one) written as .keras, which Keras's load_model()
// reads and which predicts there what predict() does here. Skipped where the TensorFlow
// environment is missing: a plain skip.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["tensorflow", "keras"], "tensorflow");
const skip = problem ?? false;
const L = gw.layers;

// name -> [input shape, input dtype, the layers on the input].
const MODELS = {
    "convolutions": [[8, 8, 3], "float32", (x) => {
        const conv = new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu", "name": "conv" }).connect(x);
        const separable = new L.SeparableConv2D({ "filters": 5, "kernelSize": 3, "depthMultiplier": 2, "name": "separable" }).connect(new L.BatchNormalization({ "name": "norm" }).connect(conv));
        const up = new L.Conv2DTranspose({ "filters": 3, "kernelSize": 3, "strides": 2, "padding": "same", "name": "up" }).connect(new L.MaxPooling2D({ "name": "max" }).connect(separable));
        return new L.Dense({ "units": 3, "activation": "softmax", "name": "scores" }).connect(new L.GlobalMaxPooling2D({ "name": "global" }).connect(up));
    }],
    "sequences": [[6], "int32", (x) => {
        const embedded = new L.Embedding({ "inputDim": 20, "outputDim": 8, "name": "embed" }).connect(x);
        const attended = new L.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, "name": "mha" }).connect(embedded, embedded);
        const normal = new L.LayerNormalization({ "name": "ln" }).connect(new L.Add({ "name": "residual" }).connect(embedded, attended));
        const both = new L.Bidirectional({ "layer": new L.LSTM({ "units": 3, "returnSequences": true }), "name": "both" }).connect(normal);
        const gru = new L.GRU({ "units": 4, "returnSequences": true, "name": "gru" }).connect(both);
        return new L.Dense({ "units": 2, "name": "head" }).connect(new L.SimpleRNN({ "units": 3, "name": "rnn" }).connect(gru));
    }],
    "merging": [[5], "float32", (x) => {
        const shared = new L.Dense({ "units": 4, "activation": "tanh", "name": "shared" });
        const first = shared.connect(x);
        const second = shared.share().connect(new L.Dense({ "units": 5, "name": "before" }).connect(x));
        const merged = new L.Average({ "name": "mean" }).connect(new L.Multiply({ "name": "product" }).connect(first, second), first);
        return new L.Dense({ "units": 2, "name": "out" }).connect(new L.Concatenate({ "name": "join" }).connect(merged, second));
    }]
};

const SCRIPT = `import json, os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, keras
folder = sys.argv[1]
cases = json.load(open(folder + "/cases.json"))
results = {}
for name, case in cases.items():
    model = keras.saving.load_model(f"{folder}/{name}.keras")
    x = np.fromfile(f"{folder}/{name}.bin", dtype=np.int32 if case["dtype"] == "int32" else np.float32).reshape(case["shape"])
    results[name] = model.predict(x, verbose=0).ravel().tolist()
print(json.dumps(results))
`;

test("models of ours written as .keras load in Keras and predict there what they do here", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-export-"));
    try {
        const expected = {};
        const cases = {};
        for (const [name, [shape, dtype, make]] of Object.entries(MODELS)) {
            const input = new L.Input({ shape, dtype, "name": "x" });
            const model = await gw.model.create({ "inputs": [input], "outputs": [make(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
            const chunks = [];
            await model.export((chunk) => chunks.push(chunk), { "format": "keras" });
            writeFileSync(join(folder, `${name}.keras`), Uint8Array.from(chunks.flatMap((chunk) => [...chunk])));
            const count = 3 * shape.reduce((a, b) => a * b, 1);
            const values = dtype === "int32" ? Int32Array.from({ "length": count }, (_, index) => (index * 7) % 20) : Float32Array.from({ "length": count }, (_, index) => Math.sin(index * 0.7));
            writeFileSync(join(folder, `${name}.bin`), new Uint8Array(values.buffer));
            cases[name] = { "shape": [3, ...shape], dtype };
            const x = new gw.data.Tensor(values, [3, ...shape], { dtype });
            const y = await model.predict(x);
            expected[name] = [...await y.data()];
            [x, y].forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const results = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        for (const [name, values] of Object.entries(expected)) {
            assert.equal(results[name].length, values.length, name);
            values.forEach((value, index) => assert.ok(Math.abs(value - results[name][index]) <= 2e-5 * Math.max(1, Math.abs(value)), `${name}: Keras gives ${results[name][index]} for ${value}`));
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
