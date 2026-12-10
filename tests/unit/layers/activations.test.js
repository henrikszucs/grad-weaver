// The activations by name (src/activations/): what the built-in ones calculate, the dtypes they
// keep, their gradients, and their use in a layer. Custom activations are tested with the model,
// in model.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { resolve } from "../../../src/activations/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { erf } from "../../../src/ops/reference/functions.js";
import { assertClose, evaluate, newGraph } from "../../helpers/helpers.js";

// SELU's constants, and hardSigmoid: relu6(x + 3) / 6.
const [ALPHA, SCALE] = [1.6732632423543772, 1.0507009873554805];
const hardSigmoid = (x) => Math.min(Math.max(x + 3, 0), 6) / 6;

// What each activation calculates, in doubles. gelu is the tanh approximation of GPT-2 and BERT,
// geluExact x Phi(x).
const FORMULAS = {
    "tanh": Math.tanh,
    "gelu": (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))),
    "silu": (x) => x / (1 + Math.exp(-x)),
    "leakyRelu": (x) => (x > 0 ? x : 0.2 * x),
    "geluExact": (x) => 0.5 * x * (1 + erf(x / Math.SQRT2)),
    "elu": (x) => (x > 0 ? x : Math.expm1(x)),
    "selu": (x) => SCALE * (x > 0 ? x : ALPHA * Math.expm1(x)),
    "softplus": (x) => Math.log1p(Math.exp(x)),
    "softsign": (x) => x / (1 + Math.abs(x)),
    "hardSigmoid": hardSigmoid,
    "hardSilu": (x) => x * hardSigmoid(x),
    "mish": (x) => x * Math.tanh(Math.log1p(Math.exp(x))),
    "exp": Math.exp
};

const X = [-6, -3, -1.5, -1, -0.5, -0.1, 0, 0.1, 0.5, 1, 1.5, 3, 6];

// The activation `name` applied to values of a dtype: { shape, dtype, values }.
async function activate(name, values, dtype = "float32") {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [values.length], dtype);
    const [result] = await evaluate(graph, [resolve(name)(x, ops)], { "feeds": { "x": [values, [values.length], dtype] } });
    return result;
}

test("each activation calculates its formula", async () => {
    for (const [name, formula] of Object.entries(FORMULAS)) {
        assertClose((await activate(name, X, "float64")).values, X.map(formula), 1e-14);
        assertClose((await activate(name, X)).values, X.map(formula), 1e-6);
        assertClose((await activate(name, X, "float16")).values, X.map(formula), 3e-3);
    }
    // GELU's tanh approximation, as GPT-2 and BERT's code (and PyTorch's gelu with
    // approximate="tanh") give it; the exact GELU of 1 would be 0.8413447.
    assert.deepEqual((await activate("gelu", [1, -1], "float64")).values, [0.8411919906082768, -0.15880800939172324]);
    // The exact one (scipy.special.erf's): 0.5 (1 + erf(1 / sqrt(2))) = 0.8413447460685429.
    assertClose((await activate("geluExact", [1, -1], "float64")).values, [0.8413447460685429, -0.15865525393145707], 1e-15);
    assert.throws(() => resolve("swish"), /Unknown activation "swish"\. Known activations: linear, relu, sigmoid, softmax, tanh, gelu, silu, leakyRelu, geluExact, elu, selu, softplus, softsign, hardSigmoid, hardSilu, mish, exp\./);
    assert.throws(() => gw.activations.define("gelu", (x) => x), /Activation "gelu" is already defined/);
});

test("the activations at NaN, signed zeros and far from 0, where nothing overflows into NaN", async () => {
    const leaky = (await activate("leakyRelu", [NaN, -0, 0, -5])).values;
    assert.ok(Number.isNaN(leaky[0]));
    assert.ok(Object.is(leaky[1], -0) && Object.is(leaky[2], 0));
    assert.equal(leaky[3], Math.fround(Math.fround(0.2) * -5));
    // x^3 overflows float16 here, but tanh of an infinity is 1 or -1: gelu gives x, or -0.
    const far = [-1e4, 1e4, -1000, 1000];
    for (const dtype of ["float16", "float32", "float64"]) {
        assert.deepEqual((await activate("gelu", far, dtype)).values, [-0, 1e4, -0, 1000], dtype);
        assert.deepEqual((await activate("silu", far, dtype)).values, [-0, 1e4, -0, 1000], dtype);
        assert.deepEqual((await activate("tanh", far, dtype)).values, [-1, 1, -1, 1], dtype);
        // softplus is written so that exp() cannot overflow, and the others with it.
        assert.deepEqual((await activate("softplus", far, dtype)).values, [0, 1e4, 0, 1000], dtype);
        assert.deepEqual((await activate("mish", far, dtype)).values, [-0, 1e4, -0, 1000], dtype);
        assert.deepEqual((await activate("hardSilu", far, dtype)).values, [-0, 1e4, -0, 1000], dtype);
        assert.deepEqual((await activate("elu", far, dtype)).values, [-1, 1e4, -1, 1000], dtype);
    }
    for (const name of ["geluExact", "elu", "selu", "softplus", "softsign", "hardSigmoid", "hardSilu", "mish", "exp"]) {
        const values = (await activate(name, [NaN, -0, 0])).values;
        assert.ok(Number.isNaN(values[0]), name);
        assert.ok(Object.is(values[1], name === "softplus" || name === "hardSigmoid" || name === "exp" ? Math.fround(FORMULAS[name](0)) : -0), `${name}(-0)`);
    }
});

test("a float keeps its dtype through every activation; integers and bools are calculated as float32", async () => {
    for (const name of Object.keys(FORMULAS)) {
        for (const dtype of ["float16", "float64", "fp8_e4m3", "bfloat16"]) {
            const result = await activate(name, [-2, -0.5, 0, 0.75, 3], dtype);
            assert.equal(result.dtype, dtype, `${name} of ${dtype}`);
        }
        for (const [dtype, values] of [["int8", [-2, 0, 3]], ["int32", [-70000, 1, 5]], ["uint8", [250, 0, 1]], ["bool", [1, 0]]]) {
            assert.deepEqual(await activate(name, values, dtype), await activate(name, values), `${name} of ${dtype}`);
        }
    }
    // A packed float is calculated in float32 where a constant promotes it, then rounded back:
    // leakyRelu(-1.5) is -0.3, which is -0.3125 in fp8_e4m3; gelu(1) is 0.84, which is 0.8125.
    assert.deepEqual((await activate("leakyRelu", [-1.5, 2], "fp8_e4m3")).values, [-0.3125, 2]);
    assert.deepEqual((await activate("gelu", [1], "fp8_e4m3")).values, [0.8125]);
});

test("gradients flow through each activation; leakyRelu's is the incoming one or 0.2 times it", async () => {
    // Away from 0, where leakyRelu has a kink.
    const points = X.filter((value) => value !== 0);
    const step = 1e-6;
    for (const [name, formula] of Object.entries(FORMULAS)) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [points.length], "float64");
        const [gradient] = gradients(graph, ops, ops.reduceSum(resolve(name)(x, ops)), [x]);
        const [result] = await evaluate(graph, [gradient], { "feeds": { "x": [points, [points.length], "float64"] } });
        assertClose(result.values, points.map((value) => (formula(value + step) - formula(value - step)) / (2 * step)), 1e-6);
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4]);
    const [gradient] = gradients(graph, ops, ops.reduceSum(resolve("leakyRelu")(x, ops)), [x]);
    const [result] = await evaluate(graph, [gradient], { "feeds": { "x": [[-3, -0, 0, 2], [4]] } });
    assert.deepEqual(result.values, [0.2, 0.2, 0.2, 1].map(Math.fround));
});

// Starting values given in order.
class Fixed extends gw.initializers.Initializer {
    constructor(values) {
        super();
        this.values = values;
    }

    initialize() {
        return Float64Array.from(this.values);
    }
}

test("a Dense layer takes each activation by name, predicts with it, and trains through it", async () => {
    // x times the kernel plus the bias: [[1.35, 5.8], [-0.15, -0.2]].
    const x = [1, 2, 3, -1, 0.5, -2];
    const sums = [1.35, 5.8, -0.15, -0.2];
    const samples = [[1, 0, -1], [0.5, 2, 1], [-2, 1, 0], [1, 1, 1]].map((features) => ({ features, "target": [features[0] - features[1], features[2] * 0.5] }));
    for (const [name, formula] of Object.entries(FORMULAS)) {
        const input = new gw.layers.Input({ "shape": [3] });
        const output = new gw.layers.Dense({
            "units": 2,
            "activation": name,
            "kernelInitializer": new Fixed([1, -1, 0.5, 2, -0.25, 1]),
            "biasInitializer": new Fixed([0.1, -0.2])
        }).connect(input);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }) });
        const features = new gw.data.Tensor(x, [2, 3]);
        const prediction = await model.predict(features);
        assertClose(Array.from(await prediction.data()), sums.map(formula), 1e-6);
        prediction.dispose();
        features.dispose();

        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new gw.data.Tensor(sample.features, [3]), "y": new gw.data.Tensor(sample.target, [2]) }), { "batch": 4 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 30 });
        const losses = history.map((logs) => logs.losses.train[0]);
        assert.ok(losses.every(Number.isFinite) && losses.at(-1) < 0.8 * losses[0], `${name}: losses ${losses[0]} -> ${losses.at(-1)}`);
        await model.dispose();
    }
});
