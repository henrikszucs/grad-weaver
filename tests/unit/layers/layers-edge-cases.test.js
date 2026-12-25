// Edge cases of the layers, losses, metrics, optimizers and initializers, each a fixed bug: a
// frozen or shared BatchNormalization, losses and metrics of integer outputs, NaN scores in the
// accuracy metrics, options that are no finite numbers, and options that do not exist.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { optimizerFromSettings } from "../../../src/optimizers/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { chain, joined } from "../../helpers/layer-models.js";

// The training and the inference pass of one step of a model of `layers` in a row, and its
// variables after the step's assignments.
function passes(shape, layers, values, batchShape) {
    const input = new gw.layers.Input({ shape });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    const built = buildModel({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    try {
        const feeds = { [built.inputNames[0]]: new Tensor(values, batchShape) };
        const store = new VariableStore(built.graph);
        const fetches = [built.parts.outputs.training[0], built.parts.outputs.inference[0]];
        const [training, inference] = run(built.graph, { feeds, fetches, "variables": store, "assign": built.parts.trainingAssigns });
        const result = {
            "training": Array.from(training[VALUES]),
            "inference": Array.from(inference[VALUES]),
            "after": Object.fromEntries([...built.graph.variables.keys()].map((name) => [name, Array.from(store.get(name).data)])),
            "assigned": built.parts.trainingAssigns.map((node) => node.attrs.variable)
        };
        [training, inference, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
        return result;
    } finally {
        built.release();
    }
}

// What evaluate() reports for a model whose output is its input: x is the prediction, y the target.
async function measure({ losses, metrics = [], samples, shape, dtype = "float32" }) {
    const input = new gw.layers.Input({ shape, dtype });
    const model = await gw.model.create({ "inputs": [input], "outputs": [input], losses, metrics, "optimizer": new gw.optimizers.Adam() });
    try {
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, shape, { dtype }), "y": new gw.data.Tensor(y, shape, { dtype }) }), { "batch": 2 });
        dataset.add(...samples);
        return await model.evaluate(dataset);
    } finally {
        await model.dispose();
    }
}

// A fixed bug: a frozen layer still normalized with the statistics of the batch while training,
// and updated its running averages, so a pretrained part of a model did not stay what it was.
test("a frozen BatchNormalization normalizes with its averages in both passes and never updates them", () => {
    const values = [1, 10, 3, 30];
    const frozen = passes([2], [new gw.layers.BatchNormalization({ "name": "frozen", "trainable": false, "momentum": 0.5 })], values, [2, 2]);
    // The averages start at mean 0 and variance 1.
    assertClose(frozen.training, values.map((value) => value / Math.sqrt(1 + 1e-3)));
    assert.deepEqual(frozen.training, frozen.inference);
    assert.deepEqual(frozen.after["frozen/movingMean"], [0, 0]);
    assert.deepEqual(frozen.after["frozen/movingVariance"], [1, 1]);
    assert.ok(!frozen.assigned.some((name) => name.startsWith("frozen/")));
    // One that trains: the statistics of the batch, and averages that move.
    const trained = passes([2], [new gw.layers.BatchNormalization({ "name": "trained", "momentum": 0.5 })], values, [2, 2]);
    assertClose(trained.training, [-1, -1, 1, 1], 1e-3);
    assert.deepEqual(trained.after["trained/movingMean"], [1, 10]);
});

// A fixed bug: a shared BatchNormalization failed with 'Variable "bn/movingMean" is assigned
// more than once in one step'; then it was refused by name; now its nodes' updates are one
// assignment, path after path (layers-norms-shared.test.js has its values).
test("a shared BatchNormalization trains, each average assigned once in a step; a frozen one assigns nothing", async () => {
    const model = (options) => {
        const left = new gw.layers.Input({ "shape": [2] });
        const right = new gw.layers.Input({ "shape": [2] });
        const norm = new gw.layers.BatchNormalization({ "name": "norm", ...options }).connect(left);
        const twin = norm.share({ "name": "twin" }).connect(right);
        const sum = new gw.layers.Add().connect(norm, twin);
        return gw.model.create({ "inputs": [left, right], "outputs": [sum], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    };
    const dataset = new gw.data.Dataset(async (index) => ({ "x": [new gw.data.Tensor([index, 1], [2]), new gw.data.Tensor([4, -index], [2])], "y": new gw.data.Tensor([0, 0], [2]) }), { "batch": 2 });
    dataset.add(0, 1);
    for (const options of [{}, { "trainable": false }]) {
        const trained = await model(options);
        await trained.fit(dataset, { "epochs": 1 });
        const weights = await trained.getWeights();
        const mean = Array.from(await weights["norm/movingMean"].data());
        // The means of the two paths' batches are [0.5, 1] and [4, -0.5]; momentum 0.99.
        assertClose(mean, options.trainable === false ? [0, 0] : [0.99 * 0.005 + 0.04, 0.99 * 0.01 - 0.005], 1e-6);
        Object.values(weights).forEach((tensor) => tensor.dispose());
        await trained.dispose();
    }
});

// A fixed bug: the difference was taken in the output's dtype, where it wraps: uint8 3 - 5 is
// 254, and the square of 100 is 16 in a byte.
test("MeanSquaredError, MeanAbsoluteError and PSNR of integer outputs are those of the same values as floats", async () => {
    const samples = [{ "x": [0, 100], "y": [20, 0] }, { "x": [3, 7], "y": [5, 7] }];
    const results = {};
    for (const dtype of ["float32", "uint8", "int8", "int32"]) {
        results[dtype] = await measure({ samples, "shape": [2], dtype, "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError(), new gw.metrics.PSNR({ "maxValue": 255 })] });
    }
    // Squared errors 400, 10000, 4, 0; absolute errors 20, 100, 2, 0.
    assertClose(results.float32.losses, [2601]);
    assertClose(results.float32.metrics, [30.5, 10 * Math.log10(255 * 255 / 2601)]);
    for (const dtype of ["uint8", "int8", "int32"]) {
        assert.deepEqual(results[dtype], results.float32, dtype);
    }
});

// A fixed bug: where the largest score is NaN no score is below it, so every class counted as
// the largest and a model whose outputs were all NaN had an accuracy of 1.
test("a NaN score is never a right answer", async () => {
    const scores = [{ "x": [NaN, NaN, NaN], "y": [0, 1, 0] }, { "x": [1, NaN, 3], "y": [0, 0, 1] }, { "x": [1, 2, 3], "y": [0, 0, 1] }, { "x": [3, -Infinity, Infinity], "y": [0, 0, 1] }];
    const categorical = await measure({ "samples": scores, "shape": [3], "losses": [new gw.losses.SoftmaxCrossEntropy()], "metrics": [new gw.metrics.CategoricalAccuracy()] });
    assert.deepEqual(categorical.metrics, [0.5]);

    const input = new gw.layers.Input({ "shape": [3] });
    const sparse = await gw.model.create({ "inputs": [input], "outputs": [input], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "metrics": [new gw.metrics.SparseCategoricalAccuracy()], "optimizer": new gw.optimizers.Adam() });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [3]), "y": new gw.data.Tensor([y], [], { "dtype": "int32" }) }), { "batch": 2 });
    dataset.add({ "x": [NaN, NaN, NaN], "y": 1 }, { "x": [1, 2, NaN], "y": 1 }, { "x": [1, 5, 3], "y": 1 }, { "x": [1, 5, 3], "y": 2 });
    assert.deepEqual((await sparse.evaluate(dataset)).metrics, [0.25]);
    await sparse.dispose();

    // A NaN is not above the threshold, but it is not a "no" either.
    const binary = await measure({ "samples": [{ "x": [NaN, NaN], "y": [0, 1] }, { "x": [-1, 1], "y": [0, 1] }], "shape": [2], "losses": [new gw.losses.BinaryCrossEntropy()], "metrics": [new gw.metrics.BinaryAccuracy()] });
    assert.deepEqual(binary.metrics, [0.5]);
});

// A fixed bug: the checks compared (`!(value >= 0)`), which a string of digits and Infinity pass.
test("an optimizer's options are finite numbers", () => {
    const { Adam, AdamW } = gw.optimizers;
    for (const learningRate of ["0.1", Infinity, NaN, -1, null]) {
        assert.throws(() => new Adam({ learningRate }), (error) => error instanceof TypeError && /"learningRate" must be a non-negative number, a schedule or a function of the step/.test(error.message), String(learningRate));
    }
    for (const clipNorm of ["1", Infinity, 0, NaN, null]) {
        assert.throws(() => new Adam({ clipNorm }), /"clipNorm" must be a positive number/, String(clipNorm));
    }
    for (const beta of ["0.5", 1, -0.1, NaN]) {
        assert.throws(() => new Adam({ "beta1": beta }), /"beta1" must be at least 0 and below 1/);
        assert.throws(() => new AdamW({ "beta2": beta }), /"beta2" must be at least 0 and below 1/);
    }
    for (const epsilon of ["1e-7", Infinity, 0, NaN]) {
        assert.throws(() => new Adam({ epsilon }), /"epsilon" must be a positive number/);
    }
    assert.throws(() => new AdamW({ "weightDecay": "0.1" }), /"weightDecay" must be a non-negative finite number/);
    assert.throws(() => new gw.metrics.PSNR({ "maxValue": "2" }), /"maxValue" must be a positive number/);
    // A schedule that gives no number fails at its step.
    assert.throws(() => new Adam({ "learningRate": () => "0.1" }).learningRateAt(0), /The learning rate for step 0 is 0.1/);
    const adam = new Adam({ "learningRate": 0, "clipNorm": 2, "beta1": 0, "beta2": 0.5, "epsilon": 1e-3 });
    assert.deepEqual(adam.settings(), { "learningRate": 0, "clipNorm": 2, "beta1": 0, "beta2": 0.5, "epsilon": 1e-3 });
});

// Before, an option that a class does not have was ignored: `unit` for `units` gave a message
// about "units", and `lr` or `stride` silently the default.
test("a built-in class refuses an option it does not have, and a class of the user's own takes any", () => {
    const { layers, losses, metrics, optimizers, initializers } = gw;
    const refused = (create, pattern) => assert.throws(create, (error) => error instanceof TypeError && pattern.test(error.message), String(pattern));
    refused(() => new layers.Dense({ "units": 2, "activaton": "relu" }), /gw\.layers\.Dense has no option "activaton"\. Its options: units, activation, tiedTo, kernelInitializer, biasInitializer, useBias, kernelRegularizer, biasRegularizer, name, trainable, shape, dtype\./);
    refused(() => new layers.MaxPooling2D({ "poolSize": 2, "stride": 2 }), /gw\.layers\.MaxPooling2D has no option "stride"\. Its options: poolSize, strides, padding, ceilMode, name, trainable, shape, dtype\./);
    refused(() => new layers.Input({ "shape": [2], "units": 2 }), /gw\.layers\.Input has no option "units"/);
    refused(() => new layers.Layer({ "units": 2 }), /gw\.layers\.Layer has no option "units"/);
    refused(() => new layers.BatchNormalization({ "momentun": 0.9 }), /gw\.layers\.BatchNormalization has no option "momentun"/);
    refused(() => new optimizers.Adam({ "lr": 0.1 }), /gw\.optimizers\.Adam has no option "lr"\. Its options: beta1, beta2, epsilon, amsgrad, learningRate, clipNorm, clipValue, weightDecay, excludeFromWeightDecay, accumulationSteps, ema./);
    refused(() => new optimizers.AdamW({ "decay": 0.1 }), /gw\.optimizers\.AdamW has no option "decay"\. Its options: beta1, beta2, epsilon, amsgrad, learningRate, clipNorm, clipValue, weightDecay, excludeFromWeightDecay, accumulationSteps, ema./);
    refused(() => new optimizers.schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "warmup": 2 }), /gw\.optimizers\.schedules\.CosineDecay has no option "warmup"\. Its options: initialLearningRate, decaySteps, alpha, warmupTarget, warmupSteps\./);
    refused(() => optimizerFromSettings({ "type": "adam", "learningRate": 0.1, "momentum": 0.9 }), /gw\.optimizers\.Adam has no option "momentum"/);
    refused(() => new losses.MeanSquaredError({ "reduction": "sum" }), /gw\.losses\.MeanSquaredError has no option "reduction"\. Its options: name, divideBy\./);
    refused(() => new losses.SparseSoftmaxCrossEntropy({ "ignoreClas": 0 }), /gw\.losses\.SparseSoftmaxCrossEntropy has no option "ignoreClas"\. Its options: labelSmoothing, ignoreClass, classWeights, name, divideBy\./);
    refused(() => new metrics.PSNR({ "max": 255 }), /gw\.metrics\.PSNR has no option "max"\. Its options: maxValue, name, output\./);
    refused(() => new metrics.BinaryAccuracy({ "treshold": 0.5 }), /gw\.metrics\.BinaryAccuracy has no option "treshold"/);
    refused(() => new initializers.RandomUniform({ "minimum": 0 }), /gw\.initializers\.RandomUniform has no option "minimum"\. Its options: min, max, seed\./);
    refused(() => new initializers.HeNormal({ "sed": 1 }), /gw\.initializers\.HeNormal has no option "sed"\. Its options: seed\./);

    // Every declared option is taken.
    new layers.Dense({ "units": 1, "activation": "relu", "kernelInitializer": new initializers.GlorotUniform({ "seed": 1 }), "biasInitializer": new initializers.Zeros(), "useBias": false, "name": "known", "trainable": false, "shape": [2], "dtype": "float32" });
    new layers.MultiHeadAttention({ "heads": 1, "keyDim": 1, "valueDim": 1, "outputDim": 1, "causal": true, "mask": true, "dropout": 0.1, "seed": 1, "useBias": false, "kernelInitializer": new initializers.Ones(), "biasInitializer": new initializers.Zeros() });
    new layers.Conv2D({ "filters": 1, "kernelSize": 1, "strides": 1, "padding": "same", "activation": "relu", "kernelInitializer": new initializers.HeNormal(), "biasInitializer": new initializers.Zeros(), "useBias": true });
    new layers.AveragePooling2D({ "poolSize": [1, 2], "strides": 1, "padding": "same" });
    new layers.GlobalMaxPooling3D({ "keepDims": true });
    new optimizers.AdamW({ "learningRate": 0.1, "clipNorm": 1, "clipValue": 1, "beta1": 0.5, "beta2": 0.5, "epsilon": 1e-3, "amsgrad": true, "weightDecay": 0, "excludeFromWeightDecay": ["bias"] });
    const { schedules } = optimizers;
    new schedules.ExponentialDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "decayRate": 0.5, "staircase": true });
    new schedules.InverseTimeDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "decayRate": 0.5, "staircase": true });
    new schedules.PiecewiseConstantDecay({ "boundaries": [10], "values": [0.1, 0.01] });
    new schedules.PolynomialDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "endLearningRate": 0.01, "power": 2, "cycle": true });
    new schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "alpha": 0.1, "warmupTarget": 0.2, "warmupSteps": 5 });
    new schedules.CosineDecayRestarts({ "initialLearningRate": 0.1, "firstDecaySteps": 10, "tMul": 1.5, "mMul": 0.5, "alpha": 0.1 });
    new metrics.SparseCategoricalAccuracy({ "name": "right", "output": 0, "ignoreClass": 0 });

    // A class of the user's own has options of its own, also when it extends a built-in one.
    class Scaled extends layers.Dense {
        constructor(options) {
            super(options);
            this.factor = options.factor;
        }
    }
    assert.equal(new Scaled({ "units": 1, "factor": 3 }).factor, 3);
    class Custom extends layers.Layer {}
    class Schedule extends optimizers.Optimizer {}
    class Constant extends initializers.Initializer {}
    class Huber extends losses.Loss {}
    class Count extends metrics.Metric {}
    for (const type of [Custom, Schedule, Constant, Huber, Count]) {
        new type({ "anything": 1 });
    }
    // The options are still an object.
    refused(() => new layers.Dense(null), /Layer options must be an object/);
    refused(() => new initializers.Ones(3), /Initializer options must be an object/);
});

test("a layer's true-or-false options take nothing else, and share() only its name", () => {
    const { layers } = gw;
    // "false" and 0 were taken for true and false: a Dense with useBias "false" had a bias.
    const refused = (create, option) => assert.throws(create, (error) => error instanceof TypeError && error.message === `Layer "x": "${option}" must be true or false.`, option);
    refused(() => new layers.Dense({ "units": 1, "useBias": "false", "name": "x" }), "useBias");
    refused(() => new layers.Dense({ "units": 1, "trainable": 0, "name": "x" }), "trainable");
    refused(() => new layers.Conv2D({ "filters": 1, "kernelSize": 1, "useBias": 1, "name": "x" }), "useBias");
    refused(() => new layers.BatchNormalization({ "center": "no", "name": "x" }), "center");
    refused(() => new layers.LayerNormalization({ "scale": 0, "name": "x" }), "scale");
    refused(() => new layers.GroupNormalization({ "scale": null, "name": "x" }), "scale");
    refused(() => new layers.GlobalAveragePooling2D({ "keepDims": 1, "name": "x" }), "keepDims");
    refused(() => new layers.Dot({ "axes": 1, "normalize": "yes", "name": "x" }), "normalize");
    refused(() => new layers.MultiHeadAttention({ "heads": 1, "keyDim": 1, "causal": 1, "name": "x" }), "causal");
    refused(() => new layers.GroupQueryAttention({ "headDim": 1, "queryHeads": 1, "keyValueHeads": 1, "useBias": 0, "name": "x" }), "useBias");
    refused(() => new layers.Attention({ "mask": "true", "name": "x" }), "mask");
    refused(() => new layers.AdditiveAttention({ "useScale": 0, "name": "x" }), "useScale");
    for (const option of ["useBias", "returnSequences", "returnState", "goBackwards", "mask"]) {
        refused(() => new layers.SimpleRNN({ "units": 1, [option]: "no", "name": "x" }), option);
    }
    refused(() => new layers.LSTM({ "units": 1, "unitForgetBias": 1, "name": "x" }), "unitForgetBias");
    refused(() => new layers.GRU({ "units": 1, "resetAfter": 0, "name": "x" }), "resetAfter");
    assert.equal(new layers.Dense({ "units": 1, "useBias": false }).useBias, false);

    // share() took any option, and gave a misspelt name's node a generated one.
    const dense = new layers.Dense({ "units": 1 });
    assert.throws(() => dense.share({ "nmae": "twin" }), /share\(\) options: there is no option "nmae"\. The options: name\./);
    assert.throws(() => dense.share(null), /share\(\) options must be an object/);
    assert.equal(dense.share({ "name": "twin" }).name, "twin");

    // An activation of null is no activation given, as undefined is.
    for (const activation of [undefined, null]) {
        assert.throws(() => new layers.Activation({ activation, "name": "x" }), /Layer "x" needs an "activation"/);
    }
});

// A fixed bug: Ones and Constant filled their values with one fill(), which Chromium 159 does not
// do for a Float64Array of 2 GiB or more (zeros, without an error). They fill a part at a time,
// 2^22 elements: every element of a shape of more than one part has the value.
test("Ones and Constant give every element its value, also beyond one part of their filling", () => {
    const count = 2 ** 22 + 3;
    for (const [initializer, value] of [[new gw.initializers.Ones(), 1], [new gw.initializers.Constant({ "value": -0.375 }), -0.375], [new gw.initializers.Constant(), 0]]) {
        const values = initializer.initialize([count]);
        assert.ok(values instanceof Float64Array && values.length === count);
        assert.ok(values.every((each) => each === value), `every element is ${value}`);
    }
    assert.deepEqual([...new gw.initializers.Constant({ "value": 2 }).initialize([2, 3])], [2, 2, 2, 2, 2, 2]);
    assert.equal(new gw.initializers.Ones().initialize([0]).length, 0);
});

test("a layer's addVariable() refuses an initializer that is none, and a trainable that is not true or false", async () => {
    class Own extends gw.layers.Layer {
        constructor({ variable, ...options }) {
            super(options);
            this.variable = variable;
        }

        build([shape]) {
            this.weight = this.addVariable("w", shape, this.variable);
        }

        call([x], ops) {
            return ops.add(x, ops.read(this.weight));
        }
    }
    const made = (variable) => chain([3], new Own({ "name": "own", variable }));
    await assert.rejects(made({ "initializer": "zeros" }), /Layer "own": "initializer" of "w" must be an initializer/);
    await assert.rejects(made({ "trainable": "false" }), /Layer "own": "trainable" of "w" must be true or false/);
    const model = await made({ "initializer": new gw.initializers.Ones(), "trainable": false });
    assert.deepEqual(model.summary().layers.at(-1).weights.map((weight) => weight.trainable), [false]);
    await model.dispose();
});

test("PositionEmbedding and PReLU shared with an input of another shape are refused, not broadcast", async () => {
    const onBoth = (layer, steps) => joined([[4, 3], [steps, 3]], (a, b) => new gw.layers.Concatenate({ "axis": 1 }).connect(layer.connect(a), layer.share().connect(b)));
    for (const layer of [new gw.layers.PositionEmbedding({ "name": "shared" }), new gw.layers.PReLU({ "name": "shared" })]) {
        await assert.rejects(onBoth(layer, 1), /Layer "\w+": its "(positions|alpha)" were made for an input of \[4, 3\] besides the batch dimension, but it is used on one of \[1, 3\]/);
    }
    // PReLU's shared axes hold one slope for any size.
    await (await onBoth(new gw.layers.PReLU({ "sharedAxes": [1] }), 7)).dispose();
});

test("an LSTM's bias initializer may give any array-like, a transposed convolution of no positions says so, and Input(null) is refused by name", async () => {
    class Halves extends gw.initializers.Initializer {
        initialize(shape) {
            const length = shape.reduce((product, size) => product * size, 1);
            return Object.assign({ length }, new Array(length).fill(0.5));
        }
    }
    const model = await chain([2, 3], new gw.layers.LSTM({ "name": "lstm", "units": 2, "biasInitializer": new Halves() }));
    const weights = await model.getWeights();
    assert.deepEqual(Array.from(await weights["lstm/bias"].data()), [0.5, 0.5, 1, 1, 0.5, 0.5, 0.5, 0.5]);
    Object.values(weights).forEach((tensor) => tensor.dispose());
    await model.dispose();
    await assert.rejects(chain([1, 1], new gw.layers.Conv1DTranspose({ "name": "up", "filters": 1, "kernelSize": 2, "padding": "same", "outputPadding": 0 })), /Layer "up": with kernelSize \[2\], strides \[1\], padding "same" and outputPadding \[0\], an input of \[1\] positions gives a result of \[0\]/);
    assert.throws(() => new gw.layers.Input(null), /An Input layer needs a "shape"/);
});

test("Resize by a scale whose product is a whole number but for rounding gives that number", async () => {
    // 10 × 0.7 is 7 but for the last bit (6.999999999999999).
    const model = await chain([10, 1], new gw.layers.Resize({ "scale": 0.7 }));
    assert.deepEqual(model.summary().layers.at(-1).outputShapes, [["batch", 7, 1]]);
    await model.dispose();
});
