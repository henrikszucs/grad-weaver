// The activation layers: Activation, ReLU with Keras's options, LeakyReLU, PReLU and its trained
// slopes, ELU and Softmax. Their values, the dtypes they give, and what they refuse.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { chain, passes, predict } from "../../helpers/layer-models.js";

const { Activation, ReLU, LeakyReLU, PReLU, ELU, Softmax } = gw.layers;

// The values `layer` gives for `values`, one sample.
const through = (layer, values, dtype = "float32") => passes([values.length], [layer], values, [1, values.length], { dtype });

test("Activation applies an activation by name or a function", () => {
    const values = [-1, 0, 0.5, 2];
    assertClose(through(new Activation({ "activation": "tanh" }), values).training, values.map(Math.tanh));
    assert.deepEqual(through(new Activation({ "activation": (x, ops) => ops.mul(x, 2) }), values).training, [-2, 0, 1, 4]);
    assert.throws(() => new Activation(), /needs an "activation": a name, such as "relu", or a function/);
    assert.throws(() => new Activation({ "activation": "glow" }), /Unknown activation "glow"/);
});

test("ReLU: plain, with a largest value, a slope and a threshold; NaN stays NaN", () => {
    assert.deepEqual(through(new ReLU(), [-2, -0.5, 0, 3]).training, [0, 0, 0, 3]);
    assert.deepEqual(through(new ReLU({ "maxValue": 2 }), [-1, 1, 5]).training, [0, 1, 2]);
    // Below the threshold 1, half the distance to it.
    assert.deepEqual(through(new ReLU({ "negativeSlope": 0.5, "threshold": 1 }), [-1, 0.5, 1, 3, NaN]).training, [-1, -0.25, 1, 3, NaN]);
    assert.deepEqual(through(new ReLU({ "negativeSlope": 0.5, "threshold": 1, "maxValue": 2 }), [-1, 0.5, 1, 3, NaN]).training, [-1, -0.25, 1, 2, NaN]);
    // A threshold without a slope gives 0 below it, not -0, as the relu op; NaN stays NaN.
    assert.deepEqual(through(new ReLU({ "threshold": 1 }), [0.5, -3, 1, 2, NaN]).training, [0, 0, 1, 2, NaN]);
    assert.deepEqual(through(new ReLU({ "threshold": -1 }), [-2, -0.5, -0]).training, [0, -0.5, -0]);
});

test("the activation layers calculate on floats: integers become float32, a float keeps its dtype", () => {
    const ints = through(new ReLU(), [-1, 2], "int32");
    assert.deepEqual([ints.dtype, ints.training], ["float32", [0, 2]]);
    assert.equal(through(new LeakyReLU(), [-1, 2], "uint8").dtype, "float32");
    assert.equal(through(new ELU(), [-1, 2], "float64").dtype, "float64");
    assert.equal(through(new ReLU({ "maxValue": 1 }), [-1, 2], "float16").dtype, "float16");
});

test("ReLU, LeakyReLU and ELU refuse options they cannot use", () => {
    for (const maxValue of [-1, NaN, Infinity, "2"]) {
        assert.throws(() => new ReLU({ maxValue }), /"maxValue" must be a number from 0 up/);
    }
    assert.throws(() => new ReLU({ "negativeSlope": -0.1 }), /"negativeSlope" must be a number from 0 up/);
    assert.throws(() => new ReLU({ "threshold": Infinity }), /"threshold" must be a finite number/);
    assert.throws(() => new LeakyReLU({ "negativeSlope": NaN }), /"negativeSlope" must be a number from 0 up/);
    assert.throws(() => new ELU({ "alpha": "1" }), /"alpha" must be a finite number/);
});

test("LeakyReLU: Keras's slope 0.3 below 0, or another", () => {
    assertClose(through(new LeakyReLU(), [-10, 0, 2]).training, [-3, 0, 2]);
    assert.deepEqual(through(new LeakyReLU({ "negativeSlope": 0.5 }), [-4, 1, NaN]).training, [-2, 1, NaN]);
});

test("PReLU: trained slopes, one per element or shared along axes, starting as ReLU", () => {
    const values = [-1, -2, 3, 4, -5, -6];
    const layer = new PReLU({ "name": "p" });
    assert.deepEqual(passes([3], [layer], values, [2, 3]).training, [0, 0, 3, 4, 0, 0]);
    assert.deepEqual(layer.alpha.shape, [3]);
    assert.equal(layer.alpha.trainable, true);
    const sloped = passes([3], [new PReLU({ "name": "q" })], values, [2, 3], { "variables": { "q/alpha": [0.1, 0.2, 0.3] } });
    assertClose(sloped.training, [-0.1, -0.4, 3, 4, -1, -1.8]);
    // [steps 2, features 3]: one slope per feature shared by the steps, or one per step.
    const perFeature = new PReLU({ "sharedAxes": [1] });
    passes([2, 3], [perFeature], values, [1, 2, 3]);
    assert.deepEqual(perFeature.alpha.shape, [1, 3]);
    const perStep = new PReLU({ "sharedAxes": 2, "name": "r" });
    assertClose(passes([2, 3], [perStep], values, [1, 2, 3], { "variables": { "r/alpha": [0.5, 2] } }).training, [-0.5, -1, 3, 4, -10, -12]);
    assert.deepEqual(perStep.alpha.shape, [2, 1]);
});

test("PReLU refuses axes and initializers it cannot use", async () => {
    for (const sharedAxes of [[0], [1.5], "1", -1]) {
        assert.throws(() => new PReLU({ sharedAxes }), /"sharedAxes" must be an axis or an array of axes, from 1/);
    }
    assert.throws(() => new PReLU({ "alphaInitializer": {} }), /"alphaInitializer" must be an initializer, e.g. new gw.initializers.Zeros\(\)/);
    await assert.rejects(chain([2], new PReLU({ "sharedAxes": [3] })), /"sharedAxes" names axis 3, but its input has 1 besides the batch/);
});

test("ELU: x from 0 up, alpha (exp(x) - 1) below", () => {
    assertClose(through(new ELU(), [-1, 0, 2]).training, [Math.expm1(-1), 0, 2]);
    assertClose(through(new ELU({ "alpha": 0.5 }), [-2, 1]).training, [0.5 * Math.expm1(-2), 1]);
});

test("Softmax along an axis, by default the last, never the batch", async () => {
    const softmax = (row) => {
        const exps = row.map((value) => Math.exp(value - Math.max(...row)));
        return exps.map((value) => value / exps.reduce((a, b) => a + b));
    };
    const last = await chain([2, 3], new Softmax());
    assertClose((await predict(last, [[1, 2, 3, 0, 0, 5], [1, 2, 3]])).values, [...softmax([1, 2, 3]), ...softmax([0, 0, 5])]);
    await last.dispose();
    // Along axis 1, the columns: [1, 0], [2, 0] and [3, 5].
    const columns = await chain([2, 3], new Softmax({ "axis": 1 }));
    const [first, second, third] = [softmax([1, 0]), softmax([2, 0]), softmax([3, 5])];
    assertClose((await predict(columns, [[1, 2, 3, 0, 0, 5], [1, 2, 3]])).values, [first[0], second[0], third[0], first[1], second[1], third[1]]);
    await columns.dispose();
    await assert.rejects(chain([3], new Softmax({ "axis": 0 })), /"axis" cannot be the batch dimension/);
    await assert.rejects(chain([3], new Softmax({ "axis": -2 })), /"axis" cannot be the batch dimension/);
    assert.throws(() => new Softmax({ "axis": 1.5 }), /"axis" must be an integer/);
});

test("the activation layers name themselves after their type", () => {
    const layers = [
        [new Activation({ "activation": "relu" }), "activation"], [new ReLU(), "relu"], [new LeakyReLU(), "leakyRelu"],
        [new PReLU(), "prelu"], [new ELU(), "elu"], [new Softmax(), "softmax"]
    ];
    for (const [layer, type] of layers) {
        assert.match(layer.name, new RegExp(`^${type}_\\d+$`));
    }
});
