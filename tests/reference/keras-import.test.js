// gw.model.import() of Keras 3's .keras files, against Keras: a Sequential network of the
// convolution, pooling, normalization and activation layers (Conv1D and 2D, DepthwiseConv2D,
// SeparableConv2D, Conv2DTranspose, the pools, BatchNormalization with trained statistics,
// LayerNormalization, Dropout, every activation by its Keras name, the activation layers), and a
// Functional one with a nested model, a shared layer and two outputs; each predicts as Keras does.
// importWeights() of a .keras into a model of the same layers built here (layout "keras"), and
// readTensors() of one. Skipped where the TensorFlow environment is missing: a plain skip.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["tensorflow", "keras"], "tensorflow");
const skip = problem ?? false;
const L = gw.layers;

const SCRIPT = `import json, os, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np, keras
from keras import layers
folder = sys.argv[1]
keras.utils.set_random_seed(0)
activations = ["relu", "gelu", "silu", "hard_sigmoid", "elu", "selu", "softplus", "softsign", "tanh", "sigmoid", "leaky_relu", "mish", "hard_silu", "linear"]
image = keras.Input((12, 12, 3), name="image")
x = layers.Conv2D(6, 3, padding="same", activation="relu", name="conv")(image)
x = layers.BatchNormalization(name="norm")(x)
x = layers.DepthwiseConv2D(3, depth_multiplier=2, padding="same", activation="gelu", name="depthwise")(x)
x = layers.SeparableConv2D(5, 3, activation="silu", name="separable")(x)
x = layers.MaxPooling2D(name="max")(x)
x = layers.Conv2DTranspose(4, 3, strides=2, padding="same", name="transpose")(x)
x = layers.AveragePooling2D(2, name="average")(x)
x = layers.ReLU(max_value=6.0, name="relu6")(x)
x = layers.LeakyReLU(negative_slope=0.1, name="leaky")(x)
x = layers.GlobalAveragePooling2D(name="global")(x)
x = layers.LayerNormalization(name="layernorm")(x)
x = layers.Dropout(0.3, name="dropout")(x)
for index, activation in enumerate(activations):
    x = layers.Dense(6, activation=activation, name=f"dense_{activation}")(x)
x = layers.ELU(alpha=0.5, name="elu_layer")(x)
convnet = keras.Model(image, layers.Softmax(name="probabilities")(layers.Dense(3, name="scores")(x)))
data = np.random.default_rng(1).standard_normal((16, 12, 12, 3)).astype(np.float32)
convnet.compile(optimizer="sgd", loss="mse")
convnet.fit(data, np.random.default_rng(2).standard_normal((16, 3)).astype(np.float32), epochs=1, verbose=0)
convnet.save(f"{folder}/convnet.keras")
data[:3].tofile(f"{folder}/image.bin")

steps = keras.Input((10, 4), name="steps")
inner_input = keras.Input((8, 6))
inner = keras.Model(inner_input, layers.Conv1D(5, 3, activation="tanh", name="inner_conv")(inner_input), name="inner")
y = layers.Conv1D(6, 3, name="outer_conv")(steps)
y = inner(y)
shared = layers.Dense(4, activation="relu", name="shared")
first = shared(layers.GlobalMaxPooling1D(name="global_max")(y))
second = shared(layers.GlobalAveragePooling1D(name="global_average")(y))
branches = keras.Model(steps, [layers.Dense(2, name="left")(first), layers.Dense(3, name="right")(second)])
branches.save(f"{folder}/branches.keras")
series = np.random.default_rng(3).standard_normal((3, 10, 4)).astype(np.float32)
series.tofile(f"{folder}/steps.bin")
left, right = branches.predict(series, verbose=0)
print(json.dumps({"convnet": convnet.predict(data[:3], verbose=0).ravel().tolist(), "left": left.ravel().tolist(), "right": right.ravel().tolist()}))
`;

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, `${what}: the number of values`);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= 2e-5 * Math.max(1, Math.abs(expected[index])), `${what}: ${value} for ${expected[index]} at ${index}`));
};

const values = async (tensors) => Promise.all((Array.isArray(tensors) ? tensors : [tensors]).map(async (tensor) => {
    const data = [...await tensor.data()];
    tensor.dispose();
    return data;
}));

test(".keras files import as our layers and predict as Keras does; importWeights() and readTensors() of them", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const file = (name) => readFileSync(join(folder, name));
        const tensorOf = (name, shape) => new gw.data.Tensor(new Float32Array(Uint8Array.from(file(name)).buffer), shape);
        const image = tensorOf("image.bin", [3, 12, 12, 3]);
        const convnet = await gw.model.import(file("convnet.keras"));
        close((await values(await convnet.predict(image)))[0], expected.convnet, "convnet");
        const series = tensorOf("steps.bin", [3, 10, 4]);
        const branches = await gw.model.import(file("branches.keras"));
        // Several outputs come back as an array where the inputs go in as one.
        const [left, right] = await values(await branches.predict([series]));
        close(left, expected.left, "left");
        close(right, expected.right, "right");

        // The same layers built here take the weights of the file, by their names.
        const input = new L.Input({ "shape": [10, 4], "name": "steps" });
        const outer = new L.Conv1D({ "filters": 6, "kernelSize": 3, "name": "outer_conv" }).connect(input);
        const conv = new L.Conv1D({ "filters": 5, "kernelSize": 3, "activation": "tanh", "name": "inner_conv" }).connect(outer);
        const shared = new L.Dense({ "units": 4, "activation": "relu", "name": "shared" });
        const first = shared.connect(new L.GlobalMaxPooling1D().connect(conv));
        const second = shared.share().connect(new L.GlobalAveragePooling1D().connect(conv));
        const own = await gw.model.create({
            "inputs": [input], "outputs": [new L.Dense({ "units": 2, "name": "left" }).connect(first), new L.Dense({ "units": 3, "name": "right" }).connect(second)],
            "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD()
        });
        await own.importWeights(file("branches.keras"), { "layout": "keras" });
        const [ownLeft] = await values(await own.predict([series]));
        close(ownLeft, expected.left, "left, by importWeights()");
        const { tensors } = await gw.data.readTensors(file("branches.keras"));
        assert.ok(["outer_conv/0", "outer_conv/1", "inner/inner_conv/0", "shared/0", "left/1"].every((key) => key in tensors), Object.keys(tensors).join(", "));
        Object.values(tensors).forEach((tensor) => tensor.dispose());
        [image, series].forEach((tensor) => tensor.dispose());
        await Promise.all([convnet.dispose(), branches.dispose(), own.dispose()]);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
