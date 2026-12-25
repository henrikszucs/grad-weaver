// The layers of a parameter that PyTorch's models hold at a key of no module, LayerScale and
// ClassToken, and StochasticDepth, which drops a residual branch's samples: their values, that
// they train and cast their parameters to their input's dtype, what StochasticDepth draws (its
// share, its scale, its seed and steps, a checkpoint resumed), and what they refuse.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { chain, layerOn, passes, predict } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";

const { ClassToken, LayerScale, StochasticDepth } = gw.layers;

test("LayerScale: the input times a factor per channel, 1e-6 to start with, or initialValue", async () => {
    const values = [1, 2, 3, 4, 5, 6];
    const small = passes([3], [new LayerScale({ "name": "scale" })], values, [2, 3]);
    assert.deepEqual(small.after["scale/gamma"], new Array(3).fill(Math.fround(1e-6)));
    assert.deepEqual(small.inference, values.map((value) => Math.fround(value * Math.fround(1e-6))));
    // A factor per channel, the last axis, at every position.
    const given = passes([2, 3], [new LayerScale({ "initialValue": 0.5, "name": "scale" })], [...values, ...values], [2, 2, 3], { "variables": { "scale/gamma": [1, 10, 100] } });
    assert.deepEqual(given.training, [1, 20, 300, 4, 50, 600, 1, 20, 300, 4, 50, 600]);
    assert.deepEqual(given.training, given.inference);
    assert.deepEqual(passes([3], [new LayerScale({ "initialValue": 0.5, "name": "scale" })], values, [2, 3]).after["scale/gamma"], [0.5, 0.5, 0.5]);
    // Its factors train: they are the model's weights.
    const model = await chain([3], new LayerScale({ "initialValue": 1, "name": "scale" }));
    const dataset = new gw.data.Dataset(async (sample) => ({ "x": new gw.data.Tensor(sample, [3]), "y": new gw.data.Tensor([2, 2, 2], [3]) }), { "batch": 2 });
    dataset.add([1, 2, 3], [4, 5, 6]);
    await model.fit(dataset, { "epochs": 1 });
    const { "scale/gamma": gamma } = await model.getWeights();
    assert.ok(Array.from(await gamma.data()).every((value) => value !== 1), "the factors changed");
    gamma.dispose();
    await model.dispose();
});

test("ClassToken: a trained vector before each sample's steps, from its initializer", () => {
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    const zeros = passes([3, 2], [new ClassToken({ "name": "token" })], values, [2, 3, 2]);
    assert.equal(zeros.shape.join(), "2,4,2");
    assert.deepEqual(zeros.inference, [0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12]);
    const given = passes([3, 2], [new ClassToken({ "initializer": new gw.initializers.Constant({ "value": 0.25 }), "name": "token" })], values, [2, 3, 2]);
    assert.deepEqual(given.after["token/token"], [0.25, 0.25]);
    assert.deepEqual(given.training, [0.25, 0.25, 1, 2, 3, 4, 5, 6, 0.25, 0.25, 7, 8, 9, 10, 11, 12]);
});

test("LayerScale and ClassToken calculate in their input's dtype, their float32 parameters cast to it", () => {
    const x = [1 / 3, 2 / 3, 1, 4 / 3];
    const scaled = passes([2], [new LayerScale({ "initialValue": 0.1, "name": "scale" })], x, [2, 2], { "dtype": "float64" });
    assert.equal(scaled.dtype, "float64");
    assert.deepEqual(scaled.inference, x.map((value) => value * Math.fround(0.1)));
    const tokens = passes([2, 2], [new ClassToken({ "initializer": new gw.initializers.Constant({ "value": 0.1 }) })], x, [1, 2, 2], { "dtype": "float64" });
    assert.equal(tokens.dtype, "float64");
    assert.deepEqual(tokens.inference, [Math.fround(0.1), Math.fround(0.1), ...x]);
    const half = layerOn(new LayerScale({ "initialValue": 3 }), [[2]], ["float16"]);
    assert.deepEqual(half.run([[0.5, 0.25]], 1).values, [1.5, 0.75]);
    half.release();
});

test("LayerScale and ClassToken refuse inputs they cannot take", async () => {
    const ints = (layer, shape, batch) => passes(shape, [layer], new Array(batch.reduce((a, b) => a * b)).fill(1), batch, { "dtype": "int32" });
    assert.throws(() => ints(new LayerScale(), [2], [1, 2]), /scales float values, but its input is int32/);
    assert.throws(() => ints(new ClassToken(), [2, 2], [1, 2, 2]), /puts a vector before float values, but its input is int32/);
    assert.throws(() => new LayerScale({ "initialValue": Infinity }), /"initialValue" must be a finite number/);
    assert.throws(() => new LayerScale({ "initialValue": "small" }), /"initialValue" must be a finite number/);
    assert.throws(() => new ClassToken({ "initializer": "zeros" }), /"initializer" must be an initializer, e.g. new gw.initializers.Zeros\(\)/);
    assert.throws(() => new LayerScale({ "initialvalue": 1 }), /gw\.layers\.LayerScale has no option "initialvalue"/);
    await assert.rejects(chain([4], new ClassToken()), /takes sequences \[batch, steps, features\], but got an input of \[4\] besides the batch dimension/);
    await assert.rejects(chain([2, 3, 4], new ClassToken()), /takes sequences \[batch, steps, features\]/);
    // One layer on inputs of other features: its parameter was made for the first.
    const scale = new LayerScale({ "name": "scale" });
    const a = new gw.layers.Input({ "shape": [3] });
    const b = new gw.layers.Input({ "shape": [4] });
    const outputs = [scale.connect(a), scale.share({ "name": "scale2" }).connect(b)];
    await assert.rejects(gw.model.create({ "inputs": [a, b], outputs, "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() }),
        /Layer "scale2" was built for inputs of 3 features \(the last axis\), but it is used on \[batch, 4\]/);
    assert.match(new LayerScale().name, /^layerScale_\d+$/);
    assert.match(new ClassToken().name, /^classToken_\d+$/);
    // Keras has none of the three: its format and TensorFlow.js's refuse them by name.
    for (const [layer, className] of [[new LayerScale({ "name": "x" }), "LayerScale"], [new ClassToken({ "name": "x" }), "ClassToken"], [new StochasticDepth({ "rate": 0.1, "name": "x" }), "StochasticDepth"]]) {
        const model = await chain([2, 3], layer);
        for (const format of ["keras", "tfjs"]) {
            await assert.rejects(exportBytes(model, { format }), new RegExp(`layer "x" is a ${className}, which this export does not write`), `${className} ${format}`);
        }
        await model.dispose();
    }
});

test("StochasticDepth drops whole samples while training, scales the rest, and passes all otherwise", () => {
    const samples = 400;
    const ones = new Array(samples * 6).fill(1);
    const result = passes([2, 3], [new StochasticDepth({ "rate": 0.25 })], ones, [samples, 2, 3]);
    assert.deepEqual(result.inference, ones);
    let dropped = 0;
    for (let sample = 0; sample < samples; sample++) {
        const own = result.training.slice(sample * 6, (sample + 1) * 6);
        // A sample's values alike: dropped, or kept and scaled by 1 / (1 - rate).
        assert.ok(own.every((value) => value === own[0]), `sample ${sample}`);
        assert.ok(own[0] === 0 || own[0] === Math.fround(1 / 0.75), `sample ${sample}: ${own[0]}`);
        dropped += own[0] === 0 ? 1 : 0;
    }
    // A quarter of 400, within four standard deviations (8.7 each).
    assert.ok(Math.abs(dropped - 100) < 35, `dropped ${dropped} of ${samples}`);
    // "batch": one draw for the whole batch, over steps that drop it about a quarter of the time.
    const whole = Array.from({ "length": 200 }, (_, step) => passes([3], [new StochasticDepth({ "rate": 0.25, "mode": "batch" })], new Array(30).fill(1), [10, 3], { step }).training);
    assert.ok(whole.every((values) => values.every((value) => value === values[0])));
    const steps = whole.filter((values) => values[0] === 0).length;
    assert.ok(Math.abs(steps - 50) < 25, `dropped the batch in ${steps} of 200 steps`);
    // Without a rate, it passes values through, training or not.
    assert.deepEqual(passes([2, 3], [new StochasticDepth({ "rate": 0 })], ones.slice(0, 12), [2, 2, 3]).training, ones.slice(0, 12));
});

test("StochasticDepth's draws follow its seed, the layer and the step", () => {
    const values = new Array(64 * 2).fill(1);
    const draw = (options, step) => passes([2], [new StochasticDepth({ "rate": 0.5, "name": "depth", ...options })], values, [64, 2], { step }).training;
    assert.deepEqual(draw({}, 1), draw({}, 1));
    assert.notDeepEqual(draw({}, 2), draw({}, 1));
    assert.notDeepEqual(draw({ "seed": 5 }, 1), draw({}, 1));
    assert.notDeepEqual(draw({ "name": "other" }, 1), draw({}, 1));
});

test("StochasticDepth's draws resume exactly from a checkpoint", async () => {
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Array.from({ "length": 4 }, (_, j) => Math.sin(index * 3 + j)), [4]),
        "y": new gw.data.Tensor([Math.cos(index), (index % 3) / 3], [2])
    }), { "batch": 5, "shuffle": true, "seed": 7 });
    dataset.add(...Array.from({ "length": 20 }, (_, index) => index));
    const build = () => {
        const input = new gw.layers.Input({ "shape": [4] });
        const hidden = new gw.layers.Dense({ "units": 4, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(input);
        const branch = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 4 }) }).connect(hidden);
        const scaled = new LayerScale({ "initialValue": 0.5 }).connect(branch);
        const summed = new gw.layers.Add().connect(hidden, new StochasticDepth({ "rate": 0.5, "seed": 9 }).connect(scaled));
        const output = new gw.layers.Dense({ "units": 2 }).connect(summed);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }) });
    };
    const whole = await build();
    let checkpoint = null;
    const history = await whole.fit(dataset, {
        "epochs": 4,
        "callbacks": { "onEpochEnd": async (epoch) => { checkpoint = epoch === 1 ? await exportBytes(whole, { "optimizer": true }) : checkpoint; } }
    });
    const resumed = await gw.model.import(checkpoint);
    assert.deepEqual(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2));
    const probe = [[0.1, 0.2, 0.3, 0.4], [1, 4]];
    assert.deepEqual(await predict(resumed, probe), await predict(whole, probe));
    await Promise.all([whole, resumed].map((model) => model.dispose()));
});

test("StochasticDepth refuses what it cannot use", () => {
    assert.throws(() => new StochasticDepth({ "rate": 1 }), /"rate" must be a number from 0 up to, but not including, 1/);
    assert.throws(() => new StochasticDepth({}), /"rate" must be a number from 0 up to, but not including, 1/);
    assert.throws(() => new StochasticDepth({ "rate": 0.1, "mode": "sample" }), /"mode" must be "row" or "batch", but it is "sample"/);
    assert.throws(() => passes([2], [new StochasticDepth({ "rate": 0.5 })], [1, 2], [1, 2], { "dtype": "int32" }), /drops float values, but its input is int32/);
    assert.match(new StochasticDepth({ "rate": 0.1 }).name, /^stochasticDepth_\d+$/);
});
