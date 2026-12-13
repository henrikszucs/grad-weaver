// gw.model.import() of ONNX files of Keras models, written by tf2onnx and by Keras 3's own export
// (model.export(format="onnx"), which runs tf2onnx), against ONNX Runtime: a convolutional network
// (its images channels last, as Keras's, which tf2onnx transposes to ONNX's and the layout pass back:
// no transpose runs), and an LSTM (ONNX's LSTM, its states made of the batch when the model runs).
// Keras's GRU becomes a Loop (control flow), which is refused by name. Skipped where the
// TensorFlow environment lacks tf2onnx and onnxruntime (pip install tf2onnx onnxruntime into
// .venvs/tensorflow/): a plain skip.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { neededNodes } from "../../src/core/runtime/step.js";
import { INTERNALS } from "../../src/model/model.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["tensorflow", "keras", "tf2onnx", "onnxruntime"], "tensorflow");
const skip = problem === null ? false : "no Python with tensorflow, tf2onnx and onnxruntime: pip install tf2onnx onnxruntime into .venvs/tensorflow/";

const SCRIPT = `import json, os, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np, tensorflow as tf, keras, onnxruntime, tf2onnx
folder = sys.argv[1]
keras.utils.set_random_seed(0)
image = keras.Input((8, 8, 3), name="image")
y = keras.layers.Conv2D(4, 3, padding="same", activation="relu")(image)
y = keras.layers.BatchNormalization()(keras.layers.MaxPooling2D()(y))
cnn = keras.Model(image, keras.layers.Dense(3)(keras.layers.GlobalAveragePooling2D()(y)))
steps = keras.Input((6, 3), name="steps")
lstm = keras.Model(steps, keras.layers.Dense(2)(keras.layers.LSTM(4)(keras.layers.LSTM(5, return_sequences=True)(steps))))
gru = keras.Model(steps, keras.layers.GRU(4)(steps))
data = {"cnn": np.random.default_rng(4).standard_normal((3, 8, 8, 3)).astype(np.float32), "lstm": np.random.default_rng(5).standard_normal((3, 6, 3)).astype(np.float32)}
results = {}
for name, model in {"cnn": cnn, "lstm": lstm, "gru": gru}.items():
    spec = (tf.TensorSpec((None,) + model.input_shape[1:], tf.float32, name=model.inputs[0].name),)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=17, output_path=f"{folder}/{name}-tf2onnx.onnx")
    model.export(f"{folder}/{name}-keras.onnx", format="onnx")
    if name in data:
        data[name].tofile(f"{folder}/{name}.bin")
        for tool in ("tf2onnx", "keras"):
            session = onnxruntime.InferenceSession(f"{folder}/{name}-{tool}.onnx", providers=["CPUExecutionProvider"])
            results[f"{name}-{tool}"] = session.run(None, {session.get_inputs()[0].name: data[name]})[0].ravel().tolist()
print(json.dumps(results))
`;

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, `${what}: the number of values`);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= 1e-4 * Math.max(1, Math.abs(expected[index])), `${what}: ${value} for ${expected[index]}`));
};

test("files of Keras's models, from tf2onnx and from Keras's export, predict as ONNX Runtime does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-keras-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const file = (name) => readFileSync(join(folder, name));
        const inputs = { "cnn": [3, 8, 8, 3], "lstm": [3, 6, 3] };
        for (const [name, shape] of Object.entries(inputs)) {
            const x = new gw.data.Tensor(new Float32Array(Uint8Array.from(file(`${name}.bin`)).buffer), shape);
            for (const tool of ["tf2onnx", "keras"]) {
                const model = await gw.model.import(file(`${name}-${tool}.onnx`));
                const result = await model.predict(x);
                close([...await result.data()], expected[`${name}-${tool}`], `${name} of ${tool}`);
                if (name === "cnn") {
                    // The images stay channels last throughout: tf2onnx's transpose to ONNX's channels first cancels.
                    const transposes = [...neededNodes(model[INTERNALS]().built.predict.fetches, [])].filter((node) => node.op === "transpose");
                    assert.equal(transposes.length, 0, `${tool}: the transposes`);
                }
                result.dispose();
                await model.dispose();
            }
            x.dispose();
        }
        for (const tool of ["tf2onnx", "keras"]) {
            await assert.rejects(gw.model.import(file(`gru-${tool}.onnx`)), /the file has ops that are not read: Loop/);
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
