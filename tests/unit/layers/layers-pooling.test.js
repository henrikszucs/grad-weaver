// The pooling layers: MaxPooling1D to 3D and AveragePooling1D to 3D as the ops maxPool and avgPool
// with the layer's window, strides and padding, with values worked out by hand; the global ones,
// with keepDims; their names and options, what they refuse, and models of them that train, save
// and load. The ops themselves are checked in pool.test.js; Keras's own layers compute the same
// (keras-pooling.test.js, where Keras is installed).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";
import { chain, predict } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";
import { numbers } from "../../helpers/recurrent-reference.js";

const {
    MaxPooling1D, MaxPooling2D, MaxPooling3D, AveragePooling1D, AveragePooling2D, AveragePooling3D,
    GlobalMaxPooling1D, GlobalMaxPooling2D, GlobalMaxPooling3D, GlobalAveragePooling1D, GlobalAveragePooling2D, GlobalAveragePooling3D
} = gw.layers;

// What one layer makes of `values` of samples of `shape`.
async function through(layer, shape, values) {
    const model = await chain(shape, layer);
    const result = await predict(model, [values, [values.length / shape.reduce((a, b) => a * b), ...shape]]);
    await model.dispose();
    return result;
}

const count = (length) => Array.from({ "length": length }, (_, index) => index + 1);

test("MaxPooling1D to 3D and AveragePooling1D to 3D: windows with strides and padding, the padding never counted", async () => {
    // Windows of 3, 2 apart, the first starting one step before the sequence.
    const sequence = await through(new MaxPooling1D({ "poolSize": 3, "strides": 2, "padding": "same" }), [7, 1], [1, 5, 2, 8, 3, 7, 4]);
    assert.deepEqual(sequence, { "shape": [1, 4, 1], "dtype": "float32", "values": [5, 8, 8, 7] });
    const steps = await through(new AveragePooling1D({ "poolSize": 2 }), [5, 1], [1, 2, 4, 8, 16]);
    assert.deepEqual(steps.values, [1.5, 6]);
    // Windows of 2 x 2, one apart: those at the right and the bottom reach past the image.
    const image = await through(new AveragePooling2D({ "poolSize": 2, "strides": 1, "padding": "same" }), [3, 3, 1], count(9));
    assert.deepEqual(image, { "shape": [1, 3, 3, 1], "dtype": "float32", "values": [3, 4, 4.5, 6, 7, 7.5, 7.5, 8.5, 9] });
    // Windows of 2 x 3 that overlap down, and 2 apart across.
    const overlapping = await through(new MaxPooling2D({ "poolSize": [2, 3], "strides": [1, 2] }), [3, 5, 1], count(15));
    assert.deepEqual(overlapping, { "shape": [1, 2, 2, 1], "dtype": "float32", "values": [8, 10, 13, 15] });
    const volume = await through(new MaxPooling3D(), [2, 2, 3, 2], count(24));
    assert.deepEqual(volume, { "shape": [1, 1, 1, 1, 2], "dtype": "float32", "values": [21, 22] });
    const means = await through(new AveragePooling3D({ "poolSize": [2, 1, 2] }), [2, 2, 2, 1], count(8));
    assert.deepEqual(means.values, [3.5, 5.5]);

    // A layer is its op, bit for bit.
    const x = numbers(2 * 4 * 5 * 3 * 2, 4);
    const layer = await through(new AveragePooling3D({ "poolSize": [2, 3, 2], "strides": [1, 2, 1], "padding": "same" }), [4, 5, 3, 2], x);
    const { graph, ops } = newGraph();
    const input = ops.input("x", [2, 4, 5, 3, 2]);
    const [op] = await evaluate(graph, [ops.avgPool(input, [2, 3, 2], [1, 2, 1], "same")], { "feeds": { "x": [x, [2, 4, 5, 3, 2]] } });
    assert.deepEqual(layer.shape, op.shape);
    assertSameValues(layer.values, op.values);
});

test("GlobalMaxPooling1D to 3D and GlobalAveragePooling1D to 3D: each channel over the whole input, with keepDims", async () => {
    const sequence = [1, -1, 3, -3, 2, -2];
    assert.deepEqual(await through(new GlobalMaxPooling1D(), [3, 2], sequence), { "shape": [1, 2], "dtype": "float32", "values": [3, -1] });
    assert.deepEqual(await through(new GlobalAveragePooling1D({ "keepDims": true }), [3, 2], sequence), { "shape": [1, 1, 2], "dtype": "float32", "values": [2, -2] });
    assert.deepEqual((await through(new GlobalMaxPooling2D({ "keepDims": true }), [2, 2, 1], [1, 4, 2, 3])).shape, [1, 1, 1, 1]);
    assert.deepEqual(await through(new GlobalMaxPooling3D(), [2, 2, 2, 1], count(8)), { "shape": [1, 1], "dtype": "float32", "values": [8] });
    assert.deepEqual(await through(new GlobalAveragePooling3D({ "keepDims": true }), [2, 2, 2, 1], count(8)), { "shape": [1, 1, 1, 1, 1], "dtype": "float32", "values": [4.5] });
    assert.deepEqual((await through(new GlobalAveragePooling2D(), [2, 2, 3], count(12))).values, [5.5, 6.5, 7.5]);
});

test("the pooling layers refuse options they cannot use, and inputs of another rank", async () => {
    assert.throws(() => new MaxPooling1D({ "padding": "causal" }), /"padding" must be "valid" or "same"/);
    assert.throws(() => new MaxPooling1D({ "poolSize": [2, 2] }), /"poolSize" must be a whole number of at least 1, or one of them as \[size\]/);
    assert.throws(() => new AveragePooling3D({ "strides": [1, 0, 1] }), /"strides" must be a whole number of at least 1, or three of them as \[depth, height, width\]/);
    assert.throws(() => new GlobalMaxPooling2D({ "poolSize": 2 }), /GlobalMaxPooling2D has no option "poolSize"/);
    await assert.rejects(chain([8, 8, 3], new MaxPooling1D()), /needs sequences of shape \[steps, channels\] \(channels last\), but got \[8, 8, 3\]/);
    await assert.rejects(chain([8, 8, 3], new MaxPooling3D()), /needs volumes of shape \[depth, height, width, channels\]/);
    await assert.rejects(chain([8, 3], new GlobalAveragePooling3D()), /needs volumes of shape/);
    await assert.rejects(chain([1, 8, 8, 3], new AveragePooling3D()), /has a window of 2 x 2 x 2, larger than its input 1 x 8 x 8/);
    // With "same" padding, a window larger than the input fits.
    assert.deepEqual((await through(new MaxPooling1D({ "poolSize": 5, "strides": 1, "padding": "same" }), [3, 1], [1, 3, 2])).values, [3, 3, 3]);
});

test("the pooling layers name themselves after their type", () => {
    for (const [layer, name] of [
        [new MaxPooling1D(), "maxPooling1d"],
        [new MaxPooling3D(), "maxPooling3d"],
        [new AveragePooling1D(), "averagePooling1d"],
        [new AveragePooling3D(), "averagePooling3d"],
        [new GlobalMaxPooling1D(), "globalMaxPooling1d"],
        [new GlobalMaxPooling3D(), "globalMaxPooling3d"],
        [new GlobalAveragePooling1D(), "globalAveragePooling1d"],
        [new GlobalAveragePooling3D(), "globalAveragePooling3d"]
    ]) {
        assert.match(layer.name, new RegExp(`^${name}_\\d+$`));
    }
});

test("models of the pooling layers train, save and load, and predict the same", async () => {
    // Sequences: a convolution, windows that overlap, and the mean over the steps.
    const steps = new gw.layers.Input({ "shape": [9, 2] });
    let x = new gw.layers.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(steps);
    x = new MaxPooling1D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(x);
    x = new AveragePooling1D({ "poolSize": 2, "strides": 1 }).connect(x);
    x = new GlobalAveragePooling1D().connect(x);
    const model = await gw.model.create({
        "inputs": [steps],
        "outputs": [new gw.layers.Dense({ "units": 1 }).connect(x)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 })
    });
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(count(18).map((value) => Math.sin(value * (index + 1) / 4)), [9, 2]),
        "y": new gw.data.Tensor([index % 2], [1])
    }), { "batch": 4 });
    dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
    const history = await model.fit(dataset, { "epochs": 8 });
    assert.ok(history.at(-1).losses.train[0] < history[0].losses.train[0], `loss ${history[0].losses.train[0]} to ${history.at(-1).losses.train[0]}`);
    const loaded = await gw.model.import(await exportBytes(model));
    const probe = [count(36).map((value) => Math.cos(value)), [2, 9, 2]];
    assert.deepEqual(await predict(loaded, probe), await predict(model, probe));
    await Promise.all([model.dispose(), loaded.dispose()]);

    // Volumes: windows with strides, then the largest over the whole clip, kept as [1, 1, 1].
    const clip = new gw.layers.Input({ "shape": [4, 5, 5, 1] });
    let y = new gw.layers.Conv3D({ "filters": 2, "kernelSize": 2, "padding": "same", "activation": "relu" }).connect(clip);
    y = new MaxPooling3D({ "poolSize": [2, 3, 3], "strides": [2, 2, 2] }).connect(y);
    y = new AveragePooling3D({ "poolSize": 2, "strides": 1, "padding": "same" }).connect(y);
    y = new GlobalMaxPooling3D({ "keepDims": true }).connect(y);
    const volumes = await gw.model.create({
        "inputs": [clip],
        "outputs": [new gw.layers.Flatten().connect(y)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
    const again = await gw.model.import(await exportBytes(volumes));
    const clips = [count(200).map((value) => Math.sin(value / 7)), [2, 4, 5, 5, 1]];
    const made = await predict(volumes, clips);
    assert.deepEqual(made.shape, [2, 2]);
    assert.deepEqual(await predict(again, clips), made);
    await Promise.all([volumes.dispose(), again.dispose()]);
});
