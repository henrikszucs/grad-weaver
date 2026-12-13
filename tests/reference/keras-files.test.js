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

const SEQUENCES = `import json, os, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np, keras
from keras import layers
folder = sys.argv[1]
keras.utils.set_random_seed(0)
tokens = keras.Input((6,), dtype="int32", name="tokens")
x = layers.Embedding(20, 8, name="embed")(tokens)
x = layers.LayerNormalization(name="norm")(x + layers.MultiHeadAttention(2, 4, name="mha")(x, x, use_causal_mask=True))
x = layers.Bidirectional(layers.LSTM(3, return_sequences=True), name="both")(x)
x = layers.GRU(4, return_sequences=True, name="gru")(x)
x = layers.TimeDistributed(layers.Dense(5, activation="tanh"), name="each")(x)
attended = layers.Attention(use_scale=True, name="attend")([x, x])
x = layers.SimpleRNN(3, name="rnn")(layers.Concatenate(name="join")([x, attended]))
sequences = keras.Model(tokens, layers.Dense(2, name="head")(x))
sequences.layers[-1].set_weights([w + 0.1 for w in sequences.layers[-1].get_weights()])
image = keras.Input((6, 6, 2), name="image")
a = layers.Conv2D(4, 3, padding="same", name="conv")(image)
b = layers.ZeroPadding2D(((1, 0), (0, 1)), name="pad")(layers.Cropping2D(((1, 0), (0, 1)), name="crop")(a))
merged = layers.Average(name="mean")([layers.Add(name="add")([a, b]), layers.Multiply(name="mul")([a, b]), layers.Maximum(name="max")([a, b])])
merged = layers.GroupNormalization(groups=2, name="groupnorm")(layers.Subtract(name="sub")([merged, layers.Minimum(name="min")([a, b])]))
up = layers.UpSampling2D(2, interpolation="bilinear", name="up")(merged)
resized = layers.Resizing(5, 5, interpolation="bilinear", name="resize")(up)
flat = layers.Reshape((25, 4), name="reshape")(resized)
flat = layers.Permute((2, 1), name="permute")(flat)
pooled = layers.GlobalAveragePooling1D(name="pool")(flat)
repeated = layers.Flatten(name="flatten")(layers.RepeatVector(2, name="repeat")(pooled))
shapes = keras.Model(image, layers.Dot(axes=1, name="dot")([layers.Dense(3, name="left")(repeated), layers.Dense(3, name="right")(repeated)]))
ids = np.random.default_rng(4).integers(0, 20, (3, 6)).astype(np.int32)
images = np.random.default_rng(5).standard_normal((3, 6, 6, 2)).astype(np.float32)
ids.tofile(f"{folder}/ids.bin")
images.tofile(f"{folder}/images.bin")
for name, model in {"sequences": sequences, "shapes": shapes}.items():
    model.save(f"{folder}/{name}.keras")
    model.save_weights(f"{folder}/{name}.weights.h5")
    model.save(f"{folder}/{name}.h5")
print(json.dumps({"sequences": sequences.predict(ids, verbose=0).ravel().tolist(), "shapes": shapes.predict(images, verbose=0).ravel().tolist()}))
`;

test("the recurrent, attention, embedding, merging, reshaping and resizing layers; .weights.h5 and legacy .h5", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-sequences-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", SEQUENCES, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const file = (name) => readFileSync(join(folder, name));
        const ids = new gw.data.Tensor(new Int32Array(Uint8Array.from(file("ids.bin")).buffer), [3, 6], { "dtype": "int32" });
        const images = new gw.data.Tensor(new Float32Array(Uint8Array.from(file("images.bin")).buffer), [3, 6, 6, 2]);
        for (const [name, x] of [["sequences", ids], ["shapes", images]]) {
            const model = await gw.model.import(file(`${name}.keras`));
            close((await values(await model.predict(x)))[0], expected[name], name);
            // Its weights again, from the .weights.h5 (zeros first, so that they are read).
            const weights = await model.getWeights();
            await model.setWeights(Object.fromEntries(Object.entries(weights).map(([key, tensor]) => [key, new gw.data.Tensor(new Float32Array(tensor.shape.reduce((a, b) => a * b, 1)), tensor.shape)])));
            await model.importWeights(file(`${name}.weights.h5`), { "layout": "keras" });
            close((await values(await model.predict(x)))[0], expected[name], `${name}, its .weights.h5`);
            Object.values(weights).forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
        const fromWeights = await gw.data.readTensors(file("sequences.weights.h5"));
        assert.ok(["embed/0", "mha/query_dense/0", "both/forward_layer/cell/1", "gru/cell/2", "each/layer/0"].every((key) => key in fromWeights.tensors), Object.keys(fromWeights.tensors).join(", "));
        const fromLegacy = await gw.data.readTensors(file("shapes.h5"));
        assert.ok(["conv/kernel", "conv/bias", "groupnorm/gamma", "left/kernel"].every((key) => key in fromLegacy.tensors), Object.keys(fromLegacy.tensors).join(", "));
        [...Object.values(fromWeights.tensors), ...Object.values(fromLegacy.tensors), ids, images].forEach((tensor) => tensor.dispose());
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});

const COMPILED = `import json, os, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
warnings.filterwarnings("ignore")
import numpy as np, keras
from keras import layers
folder = sys.argv[1]
keras.utils.set_random_seed(0)
x = np.random.default_rng(6).standard_normal((24, 5)).astype(np.float32)
labels = (np.abs(x[:, 0] * 3).astype(int) % 3)
x.tofile(f"{folder}/x.bin")
labels.astype(np.int32).tofile(f"{folder}/labels.bin")
def made(output, loss):
    inputs = keras.Input((5,), name="x")
    hidden = layers.Dense(8, activation="relu", name="hidden")(inputs)
    model = keras.Model(inputs, output(hidden))
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss=loss, metrics=["accuracy"])
    return model
models = {
    "softmax": (made(lambda h: layers.Dense(3, activation="softmax", name="probs")(h), "categorical_crossentropy"), np.eye(3, dtype=np.float32)[labels]),
    "sparse": (made(lambda h: layers.Softmax(name="probs")(layers.Dense(3, name="scores")(h)), "sparse_categorical_crossentropy"), labels.astype(np.float32)),
    "binary": (made(lambda h: layers.Dense(1, activation="sigmoid", name="yes")(h), "binary_crossentropy"), (labels == 1).astype(np.float32)[:, None])
}
results = {}
for name, (model, y) in models.items():
    model.fit(x, y, epochs=2, batch_size=8, shuffle=False, verbose=0)
    model.save(f"{folder}/{name}.keras")
    model.save(f"{folder}/{name}.h5")
    y.tofile(f"{folder}/{name}-y.bin")
    loss, accuracy = model.evaluate(x, y, batch_size=24, verbose=0)
    results[name] = {"predictions": model.predict(x[:4], verbose=0).ravel().tolist(), "loss": loss, "accuracy": accuracy}
    model.fit(x, y, epochs=1, batch_size=8, shuffle=False, verbose=0)
    results[name]["after"] = model.predict(x[:4], verbose=0).ravel().tolist()
print(json.dumps(results))
`;

test("the compile settings: losses on the scores of a softmax or sigmoid, accuracy, and Adam going on where it stopped", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-compiled-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", COMPILED, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const file = (name) => readFileSync(join(folder, name));
        const floats = (name) => new Float32Array(Uint8Array.from(file(name)).buffer);
        const x = floats("x.bin");
        for (const [name, width] of [["softmax", 3], ["sparse", 1], ["binary", 1]]) {
            const y = floats(`${name}-y.bin`);
            const dataset = (batch) => {
                const samples = new gw.data.Dataset(async (index) => ({
                    "x": new gw.data.Tensor(x.slice(index * 5, index * 5 + 5), [5]),
                    // Class numbers alone for the sparse loss.
                    "y": name === "sparse" ? new gw.data.Tensor(Int32Array.of(y[index]), [], { "dtype": "int32" }) : new gw.data.Tensor(y.slice(index * width, (index + 1) * width), [width])
                }), { batch });
                samples.add(...Array.from({ "length": 24 }, (_, index) => index));
                return samples;
            };
            for (const extension of ["keras", "h5"]) {
                const model = await gw.model.import(file(`${name}.${extension}`));
                const first = new gw.data.Tensor(x.slice(0, 20), [4, 5]);
                close((await values(await model.predict(first)))[0], expected[name].predictions, `${name}.${extension}: the probabilities`);
                const logs = await model.evaluate(dataset(24));
                assert.ok(Math.abs(logs.losses[0] - expected[name].loss) < 1e-5, `${name}.${extension}: loss ${logs.losses[0]}, Keras's ${expected[name].loss}`);
                assert.ok(Math.abs(logs.metrics[0] - expected[name].accuracy) < 1e-6, `${name}.${extension}: accuracy ${logs.metrics[0]}, Keras's ${expected[name].accuracy}`);
                // One more epoch, as Keras's: Adam's state and step come from the file.
                await model.fit(dataset(8), { "epochs": 1 });
                close((await values(await model.predict(first)))[0], expected[name].after, `${name}.${extension}: after one more epoch`);
                first.dispose();
                await model.dispose();
            }
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
