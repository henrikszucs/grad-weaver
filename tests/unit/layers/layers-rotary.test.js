// Rotary positions (`rotary` of MultiHeadAttention and GroupQueryAttention,
// src/layers/attention/rotary.js): the rotation and the layers against the formula in doubles,
// written here on its own (pairs of a head's halves, as Hugging Face's Llama has them); its
// gradient, the rotation back; a step of the decoding pass, bit for bit; the dtypes; the compiled
// step against the interpreter; what is refused; and a model that trains, saves and loads.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { Random } from "../../../src/core/random.js";
import { rotated, rotatedAt } from "../../../src/layers/attention/rotary.js";
import { buildModel, LEARNING_RATE } from "../../../src/model/build/index.js";
import { assertClose, assertSameValues, compareWithInterpreter, CPU, evaluate, newGraph } from "../../helpers/helpers.js";
import { layerOn, predict } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";

const { Dense, GroupQueryAttention, Input, MultiHeadAttention } = gw.layers;
const device = await CPU.module.createDevice({ "resource": "test-device" });

const random = new Random(8, "rotary");
const normals = (count) => Array.from({ "length": count }, () => random.normal());

// --- The formula, in doubles ------------------------------------------------------------------

// One head's features at `position`: feature i and feature i + size / 2 are a pair, turned by
// position * base^(-2i / size). `sign` -1 turns back.
function turnedByHand(features, position, base = 10000, sign = 1) {
    const half = features.length / 2;
    const result = new Array(features.length);
    for (let pair = 0; pair < half; pair++) {
        const angle = sign * position * base ** (-2 * pair / features.length);
        result[pair] = features[pair] * Math.cos(angle) - features[pair + half] * Math.sin(angle);
        result[pair + half] = features[pair + half] * Math.cos(angle) + features[pair] * Math.sin(angle);
    }
    return result;
}

// Values [batch, length, heads, size], flat, each head of each position turned by its position.
function allTurned(values, [batch, length, heads, size], base, sign = 1) {
    const result = [];
    for (let at = 0; at < batch * length * heads; at++) {
        result.push(...turnedByHand(values.slice(at * size, (at + 1) * size), Math.floor(at / heads) % length, base, sign));
    }
    return result;
}

const rowsOf = (values, rows, columns) => Array.from({ "length": rows }, (_, row) => values.slice(row * columns, (row + 1) * columns));
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const project = (rows, { kernel, bias }, units) => rows.map((row) => Array.from({ "length": units }, (_, unit) => row.reduce((sum, value, index) => sum + value * kernel[index * units + unit], bias[unit])));

/**
 * Attention with rotary positions of one sample: `query` and `key` (which is the value too) as
 * rows, the layer's weights, `heads` query heads on `keyValueHeads` key and value heads of `size`
 * numbers. Each query is turned by its step and each key by its position, then scored.
 */
function attentionByHand({ query, key }, weights, { heads, keyValueHeads = heads, size, base, causal }) {
    const part = (row, head) => row.slice(head * size, (head + 1) * size);
    const queries = project(query, weights.query, heads * size);
    const keys = project(key, weights.key, keyValueHeads * size);
    const values = project(key, weights.value, keyValueHeads * size);
    const joined = query.map(() => []);
    for (let head = 0; head < heads; head++) {
        const shared = Math.floor(head / (heads / keyValueHeads));
        const turnedKeys = keys.map((row, position) => turnedByHand(part(row, shared), position, base));
        queries.forEach((row, step) => {
            const turnedQuery = turnedByHand(part(row, head), step, base);
            const scores = turnedKeys.map((other, position) => (causal && position > step ? -1e9 : dot(turnedQuery, other) / Math.sqrt(size)));
            const largest = Math.max(...scores);
            const exps = scores.map((score) => Math.exp(score - largest));
            const total = exps.reduce((a, b) => a + b);
            for (let column = 0; column < size; column++) {
                joined[step].push(exps.reduce((sum, weight, position) => sum + (weight / total) * part(values[position], shared)[column], 0));
            }
        });
    }
    return project(joined, weights.output, query[0].length);
}

// Runs `layer` on random sequences of `shapes` ([query] or [query, value]) of `dtype` and compares
// it with attentionByHand().
function compareByHand(layer, shapes, sizes, dtype = "float32", tolerance = 1e-5) {
    const batch = 2;
    const model = layerOn(layer, shapes, shapes.map(() => dtype));
    const samples = shapes.map(([length, features]) => normals(batch * length * features));
    const result = model.run(samples, batch);
    const weights = Object.fromEntries(["query", "key", "value", "output"].map((name) => [name, { "kernel": model.weight(`${name}/kernel`), "bias": model.weight(`${name}/bias`) }]));
    const expected = [];
    for (let sample = 0; sample < batch; sample++) {
        const [query, key = query] = shapes.map(([length, features], index) => rowsOf(samples[index].slice(sample * length * features, (sample + 1) * length * features), length, features));
        expected.push(...attentionByHand({ query, key }, weights, { "base": 10000, "causal": false, ...sizes }).flat());
    }
    assertClose(result.values, expected, tolerance);
    model.release();
}

const biased = { "biasInitializer": new gw.initializers.RandomUniform({ "min": -0.5, "max": 0.5 }) };

// --- Tests --------------------------------------------------------------------------------------

test("the rotation turns each pair of a head's halves by position * base^(-2i / size), as the formula in doubles", async () => {
    // A packed float (bfloat16) is multiplied in float32 and rounded back to its own dtype.
    const cases = [[[2, 5, 3, 6], 10000, "float64", 1e-12], [[1, 7, 2, 4], 50, "float32", 1e-5], [[2, 3, 1, 2], 10000, "float16", 5e-3], [[1, 4, 2, 4], 10000, "bfloat16", 5e-2]];
    for (const [shape, base, dtype, tolerance] of cases) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", shape, dtype);
        const values = normals(shape.reduce((a, b) => a * b));
        const [result] = await evaluate(graph, [rotated(ops, x, { base })], { "feeds": { "x": [values, shape, dtype] } });
        assert.equal(result.dtype, dtype);
        assert.deepEqual(result.shape, shape);
        assertClose(result.values, allTurned(values, shape, base), tolerance);
        // Position 0 is not turned at all.
        if (dtype === "float64") {
            assertSameValues(result.values.slice(0, shape[2] * shape[3]), values.slice(0, shape[2] * shape[3]), "position 0");
        }
    }
});

test("the gradient of the rotation is the rotation back", async () => {
    const shape = [2, 4, 2, 6];
    const { graph, ops } = newGraph();
    const x = ops.input("x", shape, "float64");
    const weights = normals(2 * 4 * 2 * 6);
    const loss = ops.reduceSum(ops.mul(rotated(ops, x, { "base": 10000 }), ops.constant(weights, shape, "float64")));
    const [gradient] = gradients(graph, ops, loss, [x]);
    const [result] = await evaluate(graph, [gradient], { "feeds": { "x": [normals(weights.length), shape, "float64"] } });
    assertClose(result.values, allTurned(weights, shape, 10000, -1), 1e-12);
});

test("a step of the decoding pass is rotated as its position of the whole sequence is, bit for bit", async () => {
    const [batch, length, heads, size] = [2, 6, 3, 4];
    const { graph, ops } = newGraph();
    const x = ops.input("x", [batch, length, heads, size], "float32");
    const step = ops.input("step", [batch, 1, heads, size], "float32");
    const position = ops.input("position", [], "int32");
    const fetches = [rotated(ops, x, { "base": 100 }), rotatedAt(ops, step, position, length, { "base": 100 })];
    const values = normals(batch * length * heads * size);
    const rows = rowsOf(values, batch * length, heads * size);
    for (let at = 0; at < length; at++) {
        const steps = [rows[at], rows[length + at]].flat();
        const [whole, one] = await evaluate(graph, fetches, { "feeds": { "x": [values, [batch, length, heads, size]], "step": [steps, [batch, 1, heads, size]], "position": [[at], [], "int32"] } });
        const expected = rowsOf(whole.values, batch * length, heads * size);
        assertSameValues(one.values, [expected[at], expected[length + at]].flat(), `position ${at}`);
    }
});

test("MultiHeadAttention and GroupQueryAttention with rotary positions, as calculated by hand: itself, another sequence, a base, float64", () => {
    compareByHand(new MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, "rotary": true, ...biased }), [[5, 3]], { "heads": 2, "size": 4 });
    compareByHand(new MultiHeadAttention({ "name": "attention", "heads": 3, "keyDim": 2, "rotary": { "base": 20 }, "causal": true, ...biased }), [[6, 4]], { "heads": 3, "size": 2, "base": 20, "causal": true });
    // Another sequence: its keys are turned by their own positions, the queries by their steps.
    compareByHand(new MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 6, "rotary": true, ...biased }), [[4, 3], [7, 5]], { "heads": 2, "size": 6 });
    compareByHand(new GroupQueryAttention({ "name": "attention", "queryHeads": 4, "keyValueHeads": 2, "headDim": 4, "rotary": true, "causal": true, ...biased }), [[5, 3]], { "heads": 4, "keyValueHeads": 2, "size": 4, "causal": true });
    compareByHand(new GroupQueryAttention({ "name": "attention", "queryHeads": 2, "keyValueHeads": 1, "headDim": 2, "rotary": { "base": 7 }, ...biased }), [[3, 4], [6, 4]], { "heads": 2, "keyValueHeads": 1, "size": 2, "base": 7 });
    compareByHand(new MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, "rotary": true, ...biased }), [[5, 3]], { "heads": 2, "size": 4 }, "float64", 1e-6);
});

test("rotary positions tell the steps apart: without them, a query sees the same whatever the order of the positions", () => {
    const run = (rotary, values) => {
        const model = layerOn(new MultiHeadAttention({ "name": "attention", "heads": 1, "keyDim": 4, rotary, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 3 }) }), [[1, 3], [4, 3]]);
        const result = model.run([[0.5, -1, 2], values], 1).values;
        model.release();
        return result;
    };
    const positions = rowsOf(normals(12), 4, 3);
    const reversed = [...positions].reverse();
    assertClose(run(false, positions.flat()), run(false, reversed.flat()), 1e-6);
    const [first, second] = [run(true, positions.flat()), run(true, reversed.flat())];
    assert.ok(first.some((value, index) => Math.abs(value - second[index]) > 1e-3), "the order matters with rotary positions");
});

// A small language model with rotary positions in both layers.
function rotaryModel() {
    const input = new Input({ "name": "x", "shape": [6, 8] });
    const attended = new MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, "causal": true, "rotary": true, "dropout": 0.1 }).connect(input);
    const grouped = new GroupQueryAttention({ "name": "grouped", "queryHeads": 4, "keyValueHeads": 2, "headDim": 2, "rotary": { "base": 500 } }).connect(attended);
    return { "inputs": [input], "outputs": [new Dense({ "name": "out", "units": 2 }).connect(grouped)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) };
}

test("the training step and the prediction of a model with rotary positions agree with the interpreter bit for bit", () => {
    const built = buildModel(rotaryModel());
    const feeds = {
        [built.inputNames[0]]: [normals(3 * 6 * 8), [3, 6, 8]],
        [built.targetNames[0]]: [normals(3 * 6 * 2), [3, 6, 2]],
        [LEARNING_RATE]: [[0.01], [], "float64"],
        "random:step": [[2], [], "uint32"]
    };
    compareWithInterpreter(built.graph, built.train, feeds, { "backend": CPU.name, device });
    compareWithInterpreter(built.graph, built.predict, { [built.inputNames[0]]: feeds[built.inputNames[0]] }, { "backend": CPU.name, device });
    built.release();
});

test("a model with rotary positions trains, saves and loads, and predicts the same; Keras's format refuses it by name", async () => {
    const model = await gw.model.create(rotaryModel());
    const dataset = new gw.data.Dataset(async (index) => {
        const x = Array.from({ "length": 48 }, (_, at) => Math.sin(index + at * 0.3));
        // What only the order tells: each step's target is two numbers of the step before it.
        const y = Array.from({ "length": 12 }, (_, at) => (at < 2 ? 0 : x[(Math.floor(at / 2) - 1) * 8 + (at % 2)]));
        return { "x": new gw.data.Tensor(x, [6, 8]), "y": new gw.data.Tensor(y, [6, 2]) };
    }, { "batch": 8 });
    dataset.add(...Array.from({ "length": 32 }, (_, index) => index));
    const logs = await model.fit(dataset, { "epochs": 6 });
    assert.ok(logs.at(-1).losses.train[0] < logs[0].losses.train[0], "the loss falls");
    const inputs = [normals(2 * 6 * 8), [2, 6, 8]];
    const before = await predict(model, inputs);
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(await predict(loaded, inputs), before);
    await assert.rejects(exportBytes(model, { "format": "keras" }), /layer "attention" has rotary positions \("rotary"\), which Keras's MultiHeadAttention has not/);
    await Promise.all([model.dispose(), loaded.dispose()]);
});

test("rotary positions refuse heads of an odd size, and values that are not theirs, by name", () => {
    assert.throws(() => new MultiHeadAttention({ "name": "odd", "heads": 2, "keyDim": 3, "rotary": true }), /Layer "odd": "rotary" turns pairs of each head's features, so the heads' queries and keys need an even size, but it is 3/);
    assert.throws(() => new GroupQueryAttention({ "name": "odd", "queryHeads": 2, "keyValueHeads": 1, "headDim": 5, "rotary": {} }), /need an even size, but it is 5/);
    for (const rotary of [1, "yes", null, [], { "base": 10000, "scale": 2 }]) {
        assert.throws(() => new MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, rotary }), /Layer "attention": "rotary" must be true, false or \{ base \}/);
    }
    for (const base of [1, 0, -5, Infinity, "10000"]) {
        assert.throws(() => new MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, "rotary": { base } }), /the "base" of "rotary" must be a number above 1/);
    }
    // Off, an odd size is fine.
    assert.equal(new MultiHeadAttention({ "heads": 2, "keyDim": 3, "rotary": false }).rotary, null);
    assert.deepEqual(new MultiHeadAttention({ "heads": 2, "keyDim": 4, "rotary": true }).rotary, { "base": 10000 });
});
