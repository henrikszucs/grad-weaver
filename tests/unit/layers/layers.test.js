// The layers of the op catalog (convolution, pooling, dropout, normalization, embedding and
// joining): their options, shapes and values, and what they refuse. (Dense, Flatten and Input
// are tested with the model, in model.test.js.)

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel, RANDOM_STEP } from "../../../src/model/build/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

// A model of `layers` in a row after an input of `shape`, which is not trained.
async function chain(shape, ...layers) {
    const input = new gw.layers.Input({ shape });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    return gw.model.create({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
}

async function predict(model, values, shape) {
    const input = new gw.data.Tensor(values, shape);
    const output = await model.predict(input);
    const result = { "shape": output.shape, "values": Array.from(await output.data()) };
    input.dispose();
    output.dispose();
    return result;
}

test("Conv2D: its kernel and bias, and the shape of its result", async () => {
    const conv = new gw.layers.Conv2D({ "filters": 5, "kernelSize": [3, 2], "strides": 2, "padding": "same", "activation": "relu" });
    const model = await chain([8, 7, 3], conv);
    assert.deepEqual(conv.kernel.shape, [3, 2, 3, 5]);
    assert.deepEqual(conv.bias.shape, [5]);
    const result = await predict(model, new Float32Array(2 * 8 * 7 * 3).fill(1), [2, 8, 7, 3]);
    assert.deepEqual(result.shape, [2, 4, 4, 5]);
    assert.ok(result.values.every((value) => value >= 0), "relu");
    await model.dispose();

    const plain = new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "useBias": false });
    const valid = await chain([5, 5, 1], plain);
    assert.equal(plain.bias, null);
    assert.deepEqual((await predict(valid, new Float32Array(25), [1, 5, 5, 1])).shape, [1, 3, 3, 2]);
    await valid.dispose();
});

test("Conv2D with dilationRate and groups: taps apart, and filters that see their group's channels", async () => {
    // Taps 2 rows and 3 columns apart: a 3 x 3 kernel spans 5 x 7, so "valid" leaves 4 x 2 of 8 x 8.
    const dilated = new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "dilationRate": [2, 3], "useBias": false, "kernelInitializer": new gw.initializers.Ones() });
    const model = await chain([8, 8, 1], dilated);
    assert.deepEqual(dilated.kernel.shape, [3, 3, 1, 2]);
    const image = Array.from({ "length": 64 }, (_, index) => index);
    const result = await predict(model, image, [1, 8, 8, 1]);
    assert.deepEqual(result.shape, [1, 4, 2, 2]);
    // The first result sums rows 0, 2, 4 by columns 0, 3, 6.
    const first = [0, 2, 4].flatMap((row) => [0, 3, 6].map((column) => image[row * 8 + column])).reduce((a, b) => a + b);
    assert.deepEqual(result.values.slice(0, 2), [first, first]);
    await model.dispose();

    // Two groups: filters 0 and 1 see channels 0 and 1, filters 2 and 3 channels 2 and 3. A kernel
    // of ones gives each filter the sum of its group's channels.
    const grouped = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 1, "groups": 2, "useBias": false, "kernelInitializer": new gw.initializers.Ones() });
    const pixels = await chain([1, 1, 4], grouped);
    assert.deepEqual(grouped.kernel.shape, [1, 1, 2, 4]);
    assert.deepEqual((await predict(pixels, [1, 10, 100, 1000], [1, 1, 1, 4])).values, [11, 11, 1100, 1100]);
    await pixels.dispose();

    assert.throws(() => new gw.layers.Conv2D({ "filters": 3, "kernelSize": 3, "groups": 2 }), /"groups" must be a positive integer that divides "filters" \(3\)/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "dilationRate": 0 }), /"dilationRate" must be a whole number/);
    await assert.rejects(chain([8, 8, 3], new gw.layers.Conv2D({ "filters": 4, "kernelSize": 3, "groups": 2 })), /the 3 channels of its input \[8, 8, 3\] do not split into 2 groups/);
});

test("Conv2D refuses options it cannot use, and inputs that are not images", async () => {
    assert.throws(() => new gw.layers.Conv2D({ "filters": 0, "kernelSize": 3 }), /"filters" must be a positive integer/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2 }), /"kernelSize" must be a whole number/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": [3] }), /"kernelSize" must be a whole number/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "strides": 0 }), /"strides" must be a whole number/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "padding": "full" }), /"padding" must be "valid" or "same"/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "kernelInitializer": {} }), /"kernelInitializer" must be an initializer/);
    // Grey images need a channel axis: [height, width, 1].
    await assert.rejects(chain([8, 8], new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3 })), /needs images of shape \[height, width, channels\] \(channels last\)/);
});

test("pooling: windows that do not overlap, and pooling over the whole image", async () => {
    // A 4 x 4 image with two channels: the second is the first times -1.
    const first = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    const values = first.flatMap((value) => [value, -value]);
    const max = await chain([4, 4, 2], new gw.layers.MaxPooling2D());
    assert.deepEqual(await predict(max, values, [1, 4, 4, 2]), { "shape": [1, 2, 2, 2], "values": [6, -1, 8, -3, 14, -9, 16, -11] });
    await max.dispose();
    const average = await chain([4, 4, 2], new gw.layers.AveragePooling2D({ "poolSize": [2, 4] }));
    assert.deepEqual(await predict(average, values, [1, 4, 4, 2]), { "shape": [1, 2, 1, 2], "values": [4.5, -4.5, 12.5, -12.5] });
    await average.dispose();
    const globalAverage = await chain([4, 4, 2], new gw.layers.GlobalAveragePooling2D());
    assert.deepEqual(await predict(globalAverage, values, [1, 4, 4, 2]), { "shape": [1, 2], "values": [8.5, -8.5] });
    await globalAverage.dispose();
    const globalMax = await chain([4, 4, 2], new gw.layers.GlobalMaxPooling2D());
    assert.deepEqual(await predict(globalMax, values, [1, 4, 4, 2]), { "shape": [1, 2], "values": [16, -1] });
    await globalMax.dispose();
});

test("pooling with \"valid\" padding leaves out a rest, and refuses a window larger than the image", async () => {
    // Before, an image whose size was not a multiple of the window was refused.
    const rest = await chain([5, 4, 1], new gw.layers.MaxPooling2D());
    assert.deepEqual(await predict(rest, Array.from({ "length": 20 }, (_, index) => index + 1), [1, 5, 4, 1]), { "shape": [1, 2, 2, 1], "values": [6, 8, 14, 16] });
    await rest.dispose();
    await assert.rejects(chain([3, 6, 1], new gw.layers.AveragePooling2D({ "poolSize": 4 })), /has a window of 4 x 4, larger than its input 3 x 6: give it padding "same", or a smaller window/);
    await assert.rejects(chain([16], new gw.layers.GlobalAveragePooling2D()), /channels last/);
    assert.throws(() => new gw.layers.MaxPooling2D({ "poolSize": 0 }), /"poolSize" must be a whole number/);
});

test("the convolution and pooling layers name themselves after their type", () => {
    assert.match(new gw.layers.Conv2D({ "filters": 1, "kernelSize": 1 }).name, /^conv2d_\d+$/);
    assert.match(new gw.layers.MaxPooling2D().name, /^maxPooling2d_\d+$/);
    assert.match(new gw.layers.AveragePooling2D().name, /^averagePooling2d_\d+$/);
    assert.match(new gw.layers.GlobalAveragePooling2D().name, /^globalAveragePooling2d_\d+$/);
    assert.match(new gw.layers.GlobalMaxPooling2D().name, /^globalMaxPooling2d_\d+$/);
});

// --- Dropout, normalization, embedding and joining --------------------------------------------

// The output of `layers` (in a row after an input of `shape`) in the training pass and in the
// inference pass of one step, without training. Values of the variables can be given by name.
function passes(shape, layers, values, batchShape, { step = 0, dtype = "float32", variables = {} } = {}) {
    const input = new gw.layers.Input({ shape, dtype });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    const built = buildModel({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    try {
        const feeds = { [built.inputNames[0]]: new Tensor(values, batchShape, { dtype }) };
        if (built.graph.inputs.has(RANDOM_STEP)) {
            feeds[RANDOM_STEP] = new Tensor([step], [], { "dtype": "uint32" });
        }
        const store = new VariableStore(built.graph);
        for (const [name, data] of Object.entries(variables)) {
            store.set(name, Float32Array.from(data));
        }
        const fetches = [built.parts.outputs.training[0], built.parts.outputs.inference[0]];
        const [training, inference] = run(built.graph, { feeds, fetches, "variables": store, "assign": built.parts.trainingAssigns });
        const result = {
            "shape": training.shape,
            "training": Array.from(training[VALUES]),
            "inference": Array.from(inference[VALUES]),
            // The variables after the step's assignments (the running averages).
            "after": Object.fromEntries([...built.graph.variables.keys()].map((name) => [name, Array.from(store.get(name).data)]))
        };
        [training, inference, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
        return result;
    } finally {
        built.release();
    }
}

test("Dropout drops a share of the values while training, scales the rest, and passes all otherwise", () => {
    const ones = new Array(4000).fill(1);
    const result = passes([1000], [new gw.layers.Dropout({ "rate": 0.25 })], ones, [4, 1000]);
    const dropped = result.training.filter((value) => value === 0).length / ones.length;
    assert.ok(Math.abs(dropped - 0.25) < 0.03, `dropped ${dropped}`);
    assert.ok(result.training.every((value) => value === 0 || value === Math.fround(1 / 0.75)));
    assert.deepEqual(result.inference, ones);
    assert.deepEqual(passes([3], [new gw.layers.Dropout({ "rate": 0 })], [1, 2, 3], [1, 3]).training, [1, 2, 3]);
});

test("Dropout draws follow the seed, the layer and the step, and nothing else", () => {
    const values = Array.from({ "length": 200 }, (_, index) => index + 1);
    const draw = (options, step, name) => passes([200], [new gw.layers.Dropout({ "rate": 0.5, ...options, ...(name ? { name } : {}) })], values, [1, 200], { step }).training;
    const first = draw({}, 3);
    // Unnamed layers at the same position draw alike, however many layers were created before.
    assert.deepEqual(draw({}, 3), first);
    assert.deepEqual(draw({ "name": "drop" }, 3), draw({ "name": "drop" }, 3));
    for (const other of [draw({}, 4), draw({ "seed": 1 }, 3), draw({ "name": "drop" }, 3)]) {
        assert.notDeepEqual(other, first);
    }
    // Two dropout layers in one model drop different values.
    const twice = passes([200], [new gw.layers.Dropout({ "rate": 0.5 }), new gw.layers.Dropout({ "rate": 0.5 })], values, [1, 200]);
    const kept = twice.training.filter((value) => value !== 0).length;
    assert.ok(kept > 20 && kept < 80, `kept ${kept} of 200 after two halvings`);
});

test("Dropout refuses a rate it cannot use, and inputs that are not floats", () => {
    for (const rate of [1, -0.1, NaN, "0.5", undefined]) {
        assert.throws(() => new gw.layers.Dropout({ rate }), /"rate" must be a number from 0 up to, but not including, 1/);
    }
    assert.throws(() => new gw.layers.Dropout({ "rate": 0.5, "seed": -1 }), /"seed" must be an integer from 0 to 4294967295/);
    assert.throws(() => passes([3], [new gw.layers.Dropout({ "rate": 0.5 })], [1, 2, 3], [1, 3], { "dtype": "int32" }), /drops float values, but its input is int32/);
});

test("BatchNormalization: batch statistics and running averages while training, the averages otherwise", () => {
    // Two features over a batch of 4: means 2.5 and 25, variances 1.25 and 125.
    const values = [1, 10, 2, 20, 3, 30, 4, 40];
    const layer = new gw.layers.BatchNormalization({ "momentum": 0.9, "epsilon": 1e-3, "name": "norm" });
    const result = passes([2], [layer], values, [4, 2]);
    const expected = values.map((value, index) => (index % 2 === 0 ? (value - 2.5) / Math.sqrt(1.25 + 1e-3) : (value - 25) / Math.sqrt(125 + 1e-3)));
    assertClose(result.training, expected);
    // Running averages: 0.9 of the start (mean 0, variance 1) and 0.1 of the batch.
    assertClose(result.after["norm/movingMean"], [0.25, 2.5]);
    assertClose(result.after["norm/movingVariance"], [0.9 + 0.125, 0.9 + 12.5]);
    // The inference pass of the same step uses the averages from its start.
    assertClose(result.inference, values.map((value) => value / Math.sqrt(1 + 1e-3)));
    assert.deepEqual(layer.gamma.shape, [2]);
    assert.equal(layer.movingMean.trainable, false);
});

test("BatchNormalization with movingVariance \"unbiased\": PyTorch's running variance, normalized with the batch's own", async () => {
    // Two features over a batch of 4: variances 1.25 and 125, their unbiased estimates 4 / 3 of them.
    const values = [1, 10, 2, 20, 3, 30, 4, 40];
    const result = passes([2], [new gw.layers.BatchNormalization({ "momentum": 0.9, "epsilon": 1e-3, "movingVariance": "unbiased", "name": "norm" })], values, [4, 2]);
    assertClose(result.training, values.map((value, index) => (index % 2 === 0 ? (value - 2.5) / Math.sqrt(1.25 + 1e-3) : (value - 25) / Math.sqrt(125 + 1e-3))));
    assertClose(result.after["norm/movingMean"], [0.25, 2.5]);
    assertClose(result.after["norm/movingVariance"], [0.9 + 0.1 * 5 / 3, 0.9 + 0.1 * 500 / 3]);
    // Of images, a feature's values are its samples' positions: 2 samples of 3 give 6, variance
    // 17.5 / 6, unbiased 17.5 / 5.
    const images = passes([1, 3, 1], [new gw.layers.BatchNormalization({ "momentum": 0.9, "movingVariance": "unbiased", "name": "norm" })], [1, 2, 3, 4, 5, 6], [2, 1, 3, 1]);
    assertClose(images.after["norm/movingVariance"], [0.9 + 0.1 * 3.5]);
    // A feature of one value, which PyTorch refuses, keeps the batch's variance: no division by 0.
    const one = passes([2], [new gw.layers.BatchNormalization({ "momentum": 0.9, "movingVariance": "unbiased", "name": "norm" })], [1, 2], [1, 2]);
    assertClose(one.after["norm/movingVariance"], [0.9, 0.9]);
    assert.throws(() => new gw.layers.BatchNormalization({ "movingVariance": "sample" }), /"movingVariance" must be "batch" or "unbiased"/);
    // Keras's layer keeps the batch's variance: its format refuses the option by name.
    const model = await chain([2], new gw.layers.BatchNormalization({ "movingVariance": "unbiased", "name": "norm" }));
    await assert.rejects(exportBytes(model, { "format": "keras" }), /layer "norm" has "movingVariance" "unbiased", which Keras's BatchNormalization has no option for/);
    await model.dispose();
});

test("BatchNormalization along another axis, with gamma and beta, and without them", () => {
    // [batch 2, features 2, 2]: feature 0 holds 1, 2, 5, 6 (mean 3.5) and feature 1 holds 3, 4,
    // 7, 8 (mean 5.5), both with variance 4.25.
    const values = [1, 2, 3, 4, 5, 6, 7, 8];
    const variables = { "byRow/gamma": [2, 1], "byRow/beta": [0, 10] };
    const result = passes([2, 2], [new gw.layers.BatchNormalization({ "axis": 1, "name": "byRow" })], values, [2, 2, 2], { variables });
    const scale = 1 / Math.sqrt(4.25 + 1e-3);
    const expected = [-2.5, -1.5, -2.5, -1.5, 1.5, 2.5, 1.5, 2.5].map((centred, index) => (Math.floor(index / 2) % 2 === 0 ? 2 * centred * scale : centred * scale + 10));
    assertClose(result.training, expected);
    const plain = new gw.layers.BatchNormalization({ "center": false, "scale": false });
    passes([2], [plain], [1, 2, 3, 4], [2, 2]);
    assert.equal(plain.gamma, null);
    assert.equal(plain.beta, null);
    assert.throws(() => passes([2], [new gw.layers.BatchNormalization({ "axis": 0 })], [1, 2], [1, 2]), /"axis" cannot be the batch dimension/);
    assert.throws(() => new gw.layers.BatchNormalization({ "momentum": 2 }), /"momentum" must be a number from 0 to 1/);
    assert.throws(() => new gw.layers.BatchNormalization({ "epsilon": 0 }), /"epsilon" must be a positive number/);
    assert.throws(() => new gw.layers.BatchNormalization({ "axis": 1.5 }), /"axis" must be an integer/);
});

test("LayerNormalization: each sample over its features, the same while training and otherwise", () => {
    const values = [1, 2, 3, 10, 20, 60];
    const result = passes([3], [new gw.layers.LayerNormalization({ "name": "norm" })], values, [2, 3]);
    const normalized = (row) => {
        const mean = row.reduce((a, b) => a + b) / row.length;
        const variance = row.reduce((sum, value) => sum + (value - mean) ** 2, 0) / row.length;
        return row.map((value) => (value - mean) / Math.sqrt(variance + 1e-3));
    };
    assertClose(result.training, [...normalized([1, 2, 3]), ...normalized([10, 20, 60])]);
    assert.deepEqual(result.inference, result.training);
    // Over two axes, with one gamma and beta per element of them.
    const layer = new gw.layers.LayerNormalization({ "axis": [1, 2], "name": "both" });
    const grid = passes([2, 3, 2], [layer], Array.from({ "length": 12 }, (_, index) => index), [1, 2, 3, 2], { "variables": { "both/beta": [1, 1, 1, 1, 1, 1] } });
    assert.deepEqual(layer.gamma.shape, [2, 3]);
    const column = (offset) => normalized([0, 2, 4, 6, 8, 10].map((value) => value + offset));
    assertClose(grid.training, column(0).flatMap((value, index) => [value + 1, column(1)[index] + 1]));
    assert.throws(() => passes([3], [new gw.layers.LayerNormalization({ "axis": [1, -1] })], values, [2, 3]), /names the same axis twice/);
    assert.throws(() => new gw.layers.LayerNormalization({ "axis": [] }), /"axis" must be an integer or a non-empty array of integers/);
});

// Starting values 0, 1, 2, ... in order.
class Counting extends gw.initializers.Initializer {
    initialize(shape) {
        return Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, (_, index) => index);
    }
}

test("Embedding: the row of each index, zeros for an index outside the table, float indices converted", async () => {
    const embedding = new gw.layers.Embedding({ "inputDim": 4, "outputDim": 2, "embeddingsInitializer": new Counting() });
    const model = await chain([3], embedding);
    assert.deepEqual(embedding.embeddings.shape, [4, 2]);
    assert.deepEqual(await predict(model, [2, 0, 9, 3, 3, 1], [2, 3]), { "shape": [2, 3, 2], "values": [4, 5, 0, 1, 0, 0, 6, 7, 6, 7, 2, 3] });
    await model.dispose();
    const ints = new gw.layers.Embedding({ "inputDim": 3, "outputDim": 1, "embeddingsInitializer": new Counting() });
    const input = new gw.layers.Input({ "shape": [2], "dtype": "uint8" });
    const intModel = await gw.model.create({ "inputs": [input], "outputs": [ints.connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const indices = new gw.data.Tensor([2, 1], [1, 2], { "dtype": "uint8" });
    const output = await intModel.predict(indices);
    assert.deepEqual(Array.from(await output.data()), [2, 1]);
    [indices, output].forEach((tensor) => tensor.dispose());
    await intModel.dispose();
    assert.throws(() => new gw.layers.Embedding({ "inputDim": 0, "outputDim": 2 }), /"inputDim" must be a positive integer/);
    assert.throws(() => new gw.layers.Embedding({ "inputDim": 3, "outputDim": 2, "embeddingsInitializer": {} }), /"embeddingsInitializer" must be an initializer/);
});

test("Embedding trains the rows it is given, and only those", async () => {
    const embedding = new gw.layers.Embedding({ "inputDim": 5, "outputDim": 1, "embeddingsInitializer": new gw.initializers.Zeros() });
    const model = await chain([1], embedding, new gw.layers.Flatten());
    const dataset = new gw.data.Dataset(async (index) => ({ "x": new gw.data.Tensor([index], [1]), "y": new gw.data.Tensor([index * 10], [1]) }), { "batch": 3 });
    dataset.add(1, 2, 3);
    await model.fit(dataset, { "epochs": 1 });
    const rows = (await predict(model, [0, 1, 2, 3, 4], [5, 1])).values;
    assert.equal(rows[0], 0, "row 0 was not used");
    assert.equal(rows[4], 0, "row 4 was not used");
    assert.ok(rows.slice(1, 4).every((value) => value > 0), `rows ${rows}`);
    await model.dispose();
});

test("Concatenate: joins along an axis, converting dtypes, and refuses what does not fit", async () => {
    const make = async (shapes, options, dtypes = []) => {
        const inputs = shapes.map((shape, index) => new gw.layers.Input({ shape, "dtype": dtypes[index] ?? "float32" }));
        const joined = new gw.layers.Concatenate(options).connect(...inputs);
        return { inputs, "model": await gw.model.create({ inputs, "outputs": [joined], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }) };
    };
    const { model } = await make([[2], [3]], {}, ["float32", "int32"]);
    const a = new gw.data.Tensor([1, 2, 3, 4], [2, 2]);
    const b = new gw.data.Tensor([5, 6, 7, 8, 9, 10], [2, 3], { "dtype": "int32" });
    const [output] = await model.predict([a, b]);
    assert.equal(output.dtype, "float32");
    assert.deepEqual(output.shape, [2, 5]);
    assert.deepEqual(Array.from(await output.data()), [1, 2, 5, 6, 7, 3, 4, 8, 9, 10]);
    [a, b, output].forEach((tensor) => tensor.dispose());
    await model.dispose();
    await assert.rejects(make([[2, 2], [2, 3]], { "axis": 1 }), /agree except along axis 1/);
    await assert.rejects(make([[2], [2]], { "axis": 0 }), /cannot join along the batch dimension/);
    const lone = new gw.layers.Input({ "shape": [2] });
    await assert.rejects(gw.model.create({ "inputs": [lone], "outputs": [new gw.layers.Concatenate().connect(lone)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), /joins two or more inputs, but 1 is connected/);
    assert.throws(() => new gw.layers.Concatenate({ "axis": "last" }), /"axis" must be an integer/);
});

test("a layer of the user's own draws random numbers of its own from the context", () => {
    class Noise extends gw.layers.Layer {
        call([x], ops, context) {
            // Two draws: different numbers, both new in every training step.
            const first = context.randomUniform(x.shape);
            const second = context.randomUniform([...x.shape], { "seed": 9 });
            return ops.add(x, ops.sub(first, second));
        }
    }
    const values = new Array(20).fill(0);
    const result = passes([10], [new Noise()], values, [2, 10]);
    assert.ok(result.training.every((value) => value > -1 && value < 1 && value !== 0));
    assert.deepEqual(passes([10], [new Noise()], values, [2, 10]).training, result.training);
    assert.notDeepEqual(passes([10], [new Noise()], values, [2, 10], { "step": 1 }).training, result.training);

    class Careless extends gw.layers.Layer {
        constructor(options, draw) {
            super(options);
            this.draw = draw;
        }

        call([x], ops, context) {
            return ops.add(x, this.draw(context));
        }
    }
    const fails = (draw) => passes([2], [new Careless({}, draw)], [1, 2], [1, 2]);
    assert.throws(() => fails((context) => context.randomUniform([2], 3)), /randomUniform\(\) options must be an object/);
    assert.throws(() => fails((context) => context.randomUniform([2], { "seed": 0.5 })), /"seed" of randomUniform\(\) must be an integer/);
    assert.throws(() => fails((context) => context.randomUniform([-2])), /Invalid dimension -2/);
    assert.throws(() => fails((context) => context.randomNormal([2], null)), /randomNormal\(\) options must be an object/);
    // An option that a draw does not have (a misspelt "seed") is refused, not a seed of 0.
    assert.throws(() => fails((context) => context.randomUniform([2], { "sede": 3 })), /randomUniform\(\) options: there is no option "sede"\. The options: seed\./);
    assert.throws(() => fails((context) => context.randomNormal([2], { "seed": -1 })), /"seed" of randomNormal\(\) must be an integer/);
});

test("a layer draws normal random numbers from the context, as the op randomNormal of its own stream", () => {
    class Normal extends gw.layers.Layer {
        call([x], ops, context) {
            // A uniform draw, then a normal one: streams random0 and random1 of the layer.
            return ops.add(ops.mul(x, context.randomUniform(x.shape)), context.randomNormal([...x.shape], { "seed": 4 }));
        }
    }
    const values = new Array(2000).fill(0);
    const result = passes([1000], [new Normal({ "name": "noisy" })], values, [2, 1000]);
    const mean = result.training.reduce((sum, value) => sum + value, 0) / values.length;
    const deviation = Math.sqrt(result.training.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
    assert.ok(Math.abs(mean) < 0.08 && Math.abs(deviation - 1) < 0.08, `mean ${mean}, deviation ${deviation}`);
    assert.deepEqual(passes([1000], [new Normal({ "name": "noisy" })], values, [2, 1000]).training, result.training);
    assert.notDeepEqual(passes([1000], [new Normal({ "name": "noisy" })], values, [2, 1000], { "step": 1 }).training, result.training);
});

test("the new initializers: Ones, and RandomUniform within its range", () => {
    const random = new Random(1, "test");
    assert.deepEqual(Array.from(new gw.initializers.Ones().initialize([2, 2], random)), [1, 1, 1, 1]);
    const values = new gw.initializers.RandomUniform({ "min": 2, "max": 3 }).initialize([1000], random);
    assert.ok(Array.from(values).every((value) => value >= 2 && value < 3));
    const mean = Array.from(new gw.initializers.RandomUniform().initialize([4000], random)).reduce((a, b) => a + b) / 4000;
    assert.ok(Math.abs(mean) < 0.003, `mean ${mean}`);
    assert.throws(() => new gw.initializers.RandomUniform({ "min": 1, "max": 1 }), /"min" below "max"/);
    assert.throws(() => new gw.initializers.RandomUniform({ "max": Infinity }), /finite numbers/);
});

test("GlorotUniform: uniform within sqrt(6 / (fanIn + fanOut)), with the fans of dense and convolution kernels", () => {
    const random = new Random(2, "glorot");
    const glorot = new gw.initializers.GlorotUniform();
    for (const [shape, fanIn, fanOut] of [[[30, 20], 30, 20], [[3, 3, 4, 8], 36, 72], [[10], 10, 10], [[], 1, 1]]) {
        const values = Array.from(glorot.initialize(shape, random));
        const limit = Math.sqrt(6 / (fanIn + fanOut));
        assert.equal(values.length, shape.reduce((a, b) => a * b, 1));
        assert.ok(values.every((value) => Math.abs(value) <= limit), `[${shape}] within ${limit}`);
        if (values.length >= 100) {
            assert.ok(Math.max(...values.map(Math.abs)) > limit * 0.9, `[${shape}] fills its range`);
            assert.ok(Math.abs(values.reduce((a, b) => a + b) / values.length) < limit * 0.1, `[${shape}] centred on 0`);
        }
    }
});

test("the new layers name themselves after their type", () => {
    assert.match(new gw.layers.Dropout({ "rate": 0.5 }).name, /^dropout_\d+$/);
    assert.match(new gw.layers.BatchNormalization().name, /^batchNormalization_\d+$/);
    assert.match(new gw.layers.LayerNormalization().name, /^layerNormalization_\d+$/);
    assert.match(new gw.layers.Embedding({ "inputDim": 2, "outputDim": 2 }).name, /^embedding_\d+$/);
    assert.match(new gw.layers.Concatenate().name, /^concatenate_\d+$/);
});
