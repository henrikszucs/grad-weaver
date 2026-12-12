// Attention, AdditiveAttention and GroupQueryAttention: their scores against a calculation by hand
// in doubles (the dot product, concat and the additive score, scaled or not; heads that share a
// key and value head), with one to three inputs, the causal mask and a mask input; their weights,
// names and starting values; dropout; what they refuse; and training, saving and loading.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { assertClose } from "../../helpers/helpers.js";
import { joined, layerOn, predict } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";

const { AdditiveAttention, Attention, GroupQueryAttention, Input, MultiHeadAttention } = gw.layers;

// --- A calculation by hand, in doubles --------------------------------------------------------

// What a hidden score becomes, as in the layers: a step that may look nowhere weighs all alike.
const MASKED = -1e9;
const rowsOf = (values, rows, columns) => Array.from({ "length": rows }, (_, row) => values.slice(row * columns, (row + 1) * columns));
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const looks = (value) => value > 0 || value < 0;

/**
 * Each step of `query` weighs the rows of `value` by softmax of score(query row, key row) over
 * the positions that the causal mask and `mask` (null, one value per position or a row per step)
 * allow.
 */
function weighByHand({ query, value, key }, score, { mask = null, causal = false } = {}) {
    const allowed = (step, position) => (!causal || position <= step) && (mask === null || looks(Array.isArray(mask[0]) ? mask[step][position] : mask[position]));
    return query.map((row, step) => {
        const scores = key.map((other, position) => (allowed(step, position) ? score(row, other) : MASKED));
        const largest = Math.max(...scores);
        const exps = scores.map((each) => Math.exp(each - largest));
        const total = exps.reduce((a, b) => a + b);
        return value[0].map((_, column) => exps.reduce((sum, weight, position) => sum + (weight / total) * value[position][column], 0));
    });
}

const SCORES = {
    "dot": ({ scale = 1 }) => (q, k) => scale * dot(q, k),
    "concat": ({ scale = 1, weight = 1 }) => (q, k) => weight * q.reduce((sum, value, index) => sum + Math.tanh(scale * (value + k[index])), 0),
    "additive": ({ scale = null }) => (q, k) => q.reduce((sum, value, index) => sum + (scale ? scale[index] : 1) * Math.tanh(value + k[index]), 0)
};

// The samples of a batch of each input, as rows per sample: [sample][input] -> rows.
function samplesOf(values, shapes, batch) {
    return Array.from({ "length": batch }, (_, sample) => shapes.map(([length, features], index) => rowsOf(values[index].slice(sample * length * features, (sample + 1) * length * features), length, features)));
}

// A mask input's values for one sample, as weighByHand() takes them.
function sampleMask(mask, sample) {
    const size = mask.shape.reduce((a, b) => a * b, 1);
    const values = mask.values.slice(sample * size, (sample + 1) * size);
    return mask.shape.length === 1 ? values : rowsOf(values, ...mask.shape);
}

const random = new Random(5, "attention-variants");
const normals = (count) => Array.from({ "length": count }, () => random.normal());
const BATCH = 2;

// The sequences of `count` inputs: the query [4, 3]; with a value, which is also the key, [5, 3];
// with a value [5, 2] and a key [5, 3].
const shapesOf = (count) => [[[4, 3]], [[4, 3], [5, 3]], [[4, 3], [5, 2], [5, 3]]][count - 1];
// A mask per position, of numbers, for a value of 5 positions; and one per step and position.
const PER_POSITION = { "shape": [5], "dtype": "float32", "values": [1, 0, 2, 0.5, 0, 0, 1, 1, -1, 1] };
const PER_STEP = { "shape": [4, 5], "dtype": "bool", "values": Array.from({ "length": 40 }, (_, index) => ((index * 7) % 3 === 0 ? 0 : 1)) };

/**
 * Runs `layer` (with `variables` set) on the sequences of `count` inputs (shapesOf(); one for
 * self-attention) and on `mask` if given, and compares it with weighByHand() of `score`.
 */
function compareScored(layer, count, score, { mask = null, causal = false, variables = {} } = {}) {
    const shapes = shapesOf(count);
    const model = layerOn(layer, mask ? [...shapes, mask.shape] : shapes, mask ? [...shapes.map(() => "float32"), mask.dtype] : []);
    Object.entries(variables).forEach(([name, values]) => model.setWeight(name, values));
    const samples = shapes.map(([length, features]) => normals(BATCH * length * features));
    const result = model.run(mask ? [...samples, mask.values] : samples, BATCH);
    const expected = samplesOf(samples, shapes, BATCH).flatMap(([query, value = query, key = value], sample) => weighByHand({ query, value, key }, score, { "mask": mask && sampleMask(mask, sample), causal }).flat());
    assert.deepEqual(result.shape, [BATCH, shapes[0][0], (shapes[1] ?? shapes[0])[1]]);
    assertClose(result.values, expected, 1e-5);
    model.release();
}

test("Attention scores by the dot product or by concat, scaled or not, as calculated by hand", () => {
    for (const scoreMode of ["dot", "concat"]) {
        for (const useScale of [false, true]) {
            const weights = useScale ? { "scale": 0.7, "weight": scoreMode === "concat" ? 1.3 : 1 } : { "weight": scoreMode === "concat" ? 1.3 : 1 };
            const variables = { ...(useScale ? { "scale": [0.7] } : {}), ...(scoreMode === "concat" ? { "concatScoreWeight": [1.3] } : {}) };
            const score = SCORES[scoreMode](weights);
            for (const count of [1, 2, 3]) {
                compareScored(new Attention({ scoreMode, useScale }), count, score, { variables });
            }
            compareScored(new Attention({ scoreMode, useScale, "causal": true }), 1, score, { variables, "causal": true });
            compareScored(new Attention({ scoreMode, useScale, "mask": true }), 3, score, { variables, "mask": PER_POSITION });
            compareScored(new Attention({ scoreMode, useScale, "mask": true, "causal": true }), 2, score, { variables, "mask": PER_STEP, "causal": true });
        }
    }
});

test("AdditiveAttention scores by sum(scale * tanh(query + key)), with its scale or without, as calculated by hand", () => {
    const scale = [0.5, -1.25, 2];
    for (const useScale of [true, false]) {
        const score = SCORES.additive({ "scale": useScale ? scale : null });
        const variables = useScale ? { scale } : {};
        for (const count of [1, 2, 3]) {
            compareScored(new AdditiveAttention({ useScale }), count, score, { variables });
        }
        compareScored(new AdditiveAttention({ useScale, "causal": true, "mask": true }), 1, score, { variables, "causal": true, "mask": { ...PER_STEP, "shape": [4, 4], "values": PER_STEP.values.slice(0, 32) } });
        compareScored(new AdditiveAttention({ useScale, "mask": true }), 2, score, { variables, "mask": PER_POSITION });
    }
});

// GroupQueryAttention by hand: its projections, query head h with key and value head
// floor(h / (queryHeads / keyValueHeads)), and the output projection.
function groupedByHand({ query, value, key, mask }, weights, { headDim, queryHeads, keyValueHeads, causal }) {
    const project = (rows, { kernel, bias }) => {
        const units = bias.length;
        return rows.map((row) => Array.from({ "length": units }, (_, unit) => row.reduce((sum, each, index) => sum + each * kernel[index * units + unit], bias[unit])));
    };
    const queries = project(query, weights.query);
    const keys = project(key, weights.key);
    const values = project(value, weights.value);
    const part = (rows, head) => rows.map((row) => row.slice(head * headDim, (head + 1) * headDim));
    const heads = Array.from({ "length": queryHeads }, (_, head) => {
        const shared = Math.floor(head / (queryHeads / keyValueHeads));
        return weighByHand({ "query": part(queries, head), "value": part(values, shared), "key": part(keys, shared) }, (q, k) => dot(q, k) / Math.sqrt(headDim), { mask, causal });
    });
    return project(query.map((_, step) => heads.flatMap((rows) => rows[step])), weights.output);
}

test("GroupQueryAttention shares each key and value head among the query heads in a row, as calculated by hand", () => {
    const biased = { "biasInitializer": new gw.initializers.RandomUniform({ "min": -0.5, "max": 0.5 }) };
    for (const [queryHeads, keyValueHeads] of [[4, 2], [4, 1], [3, 3]]) {
        for (const [count, mask, causal] of [[1, null, true], [3, PER_STEP, false], [2, PER_POSITION, true]]) {
            const options = { "headDim": 2, queryHeads, keyValueHeads, causal, "mask": mask !== null };
            const shapes = shapesOf(count);
            const model = layerOn(new GroupQueryAttention({ ...options, ...biased }), mask ? [...shapes, mask.shape] : shapes, mask ? [...shapes.map(() => "float32"), mask.dtype] : []);
            const weights = Object.fromEntries(["query", "key", "value", "output"].map((name) => [name, { "kernel": model.weight(`${name}/kernel`), "bias": model.weight(`${name}/bias`) }]));
            const samples = shapes.map(([length, features]) => normals(BATCH * length * features));
            const result = model.run(mask ? [...samples, mask.values] : samples, BATCH);
            const expected = samplesOf(samples, shapes, BATCH).flatMap(([query, value = query, key = value], sample) => groupedByHand({ query, value, key, "mask": mask && sampleMask(mask, sample) }, weights, options).flat());
            assert.deepEqual(result.shape, [BATCH, 4, 3]);
            assertClose(result.values, expected, 1e-5);
            model.release();
        }
    }
});

test("GroupQueryAttention with as many key and value heads as query heads is MultiHeadAttention, bit for bit", async () => {
    const shared = { "name": "attention", "causal": true, "biasInitializer": new gw.initializers.RandomUniform({ "min": -0.5, "max": 0.5 }) };
    const values = normals(BATCH * 4 * 3);
    const results = [];
    for (const layer of [new GroupQueryAttention({ ...shared, "headDim": 2, "queryHeads": 3, "keyValueHeads": 3 }), new MultiHeadAttention({ ...shared, "heads": 3, "keyDim": 2 })]) {
        const model = await joined([[4, 3]], (input) => layer.connect(input));
        results.push(await predict(model, [values, [BATCH, 4, 3]]));
        await model.dispose();
    }
    assert.deepEqual(results[0], results[1]);
});

test("the attention layers' variables: their names, shapes and starting values", () => {
    const plain = layerOn(new Attention({ "name": "plain" }), [[4, 3]]);
    assert.deepEqual(plain.variables(), {});
    plain.release();
    const scaled = layerOn(new Attention({ "name": "scaled", "useScale": true, "scoreMode": "concat" }), [[4, 3]]);
    assert.deepEqual(scaled.variables(), { "scaled/scale": { "shape": [], "values": [1] }, "scaled/concatScoreWeight": { "shape": [], "values": [1] } });
    scaled.release();
    const additive = layerOn(new AdditiveAttention({ "name": "additive" }), [[4, 6]]);
    const { "additive/scale": scale } = additive.variables();
    assert.deepEqual(scale.shape, [6]);
    // GlorotUniform of a vector, as Keras: both fans are its length.
    assert.ok(scale.values.every((value) => Math.abs(value) <= Math.sqrt(6 / 12)) && new Set(scale.values).size === 6);
    additive.release();
    const unscaled = layerOn(new AdditiveAttention({ "name": "unscaled", "useScale": false }), [[4, 6]]);
    assert.deepEqual(unscaled.variables(), {});
    unscaled.release();
    const grouped = layerOn(new GroupQueryAttention({ "name": "gqa", "headDim": 2, "queryHeads": 4, "keyValueHeads": 2 }), [[4, 3], [5, 7]]);
    const shapes = Object.fromEntries(Object.entries(grouped.variables()).map(([name, { shape }]) => [name, shape]));
    assert.deepEqual(shapes, {
        "gqa/query/kernel": [3, 8], "gqa/query/bias": [8], "gqa/key/kernel": [7, 4], "gqa/key/bias": [4],
        "gqa/value/kernel": [7, 4], "gqa/value/bias": [4], "gqa/output/kernel": [8, 3], "gqa/output/bias": [3]
    });
    grouped.release();
});

test("the attention layers drop weights only while training, the same for the same step", () => {
    for (const make of [() => new Attention({ "dropout": 0.5, "seed": 2 }), () => new Attention({ "scoreMode": "concat", "dropout": 0.5 }), () => new AdditiveAttention({ "dropout": 0.5 }), () => new GroupQueryAttention({ "headDim": 2, "queryHeads": 2, "keyValueHeads": 1, "dropout": 0.5 })]) {
        const values = normals(BATCH * 12);
        const dropping = layerOn(make(), [[4, 3]]);
        const inference = dropping.run([values], BATCH);
        const training = dropping.run([values], BATCH, { "training": true, "step": 1 });
        assert.deepEqual(dropping.run([values], BATCH, { "training": true, "step": 1 }), training);
        assert.notDeepEqual(dropping.run([values], BATCH, { "training": true, "step": 2 }).values, training.values);
        assert.notDeepEqual(training.values, inference.values);
        dropping.release();
    }
});

test("Attention, AdditiveAttention and GroupQueryAttention refuse what they cannot use", async () => {
    const build = (layer, ...shapes) => {
        const model = layerOn(layer, shapes);
        model.release();
    };
    assert.throws(() => new Attention({ "scoreMode": "general" }), /"scoreMode" must be "dot" or "concat"/);
    assert.throws(() => new AdditiveAttention({ "scoreMode": "dot" }), /gw.layers.AdditiveAttention has no option "scoreMode"/);
    assert.throws(() => new Attention({ "dropout": 1 }), /"dropout" must be a number from 0 up to/);
    assert.throws(() => new GroupQueryAttention({ "headDim": 2, "queryHeads": 4, "keyValueHeads": 3 }), /"keyValueHeads" must divide "queryHeads"/);
    assert.throws(() => new GroupQueryAttention({ "queryHeads": 4, "keyValueHeads": 2 }), /"headDim" must be a positive integer/);
    assert.throws(() => new GroupQueryAttention({ "headDim": 2, "queryHeads": 4, "keyValueHeads": 2, "keyDim": 2 }), /has no option "keyDim"/);
    assert.throws(() => build(new Attention(), [4, 3], [5, 2], [5, 4]), /one number of features, but have \[4, 3\] and \[5, 4\]/);
    assert.throws(() => build(new AdditiveAttention(), [4, 3], [5, 2]), /one number of features/);
    assert.throws(() => build(new Attention(), [4, 3], [5, 3], [6, 3]), /the key and the value need one number of positions/);
    assert.throws(() => build(new Attention({ "mask": true }), [4, 3], [3]), /its mask must be \[4\]/);
    assert.throws(() => build(new GroupQueryAttention({ "headDim": 2, "queryHeads": 2, "keyValueHeads": 1 }), [4]), /takes sequences \[batch, steps, features\]/);
    const tokens = new Input({ "shape": [4, 3], "dtype": "int32" });
    await assert.rejects(gw.model.create({ "inputs": [tokens], "outputs": [new Attention().connect(tokens)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), /takes float sequences/);
});

test("models with Attention, AdditiveAttention and GroupQueryAttention train, save and load, and predict the same", async () => {
    const query = new Input({ "shape": [4, 3] });
    const memory = new Input({ "shape": [5, 3] });
    const allowed = new Input({ "shape": [5] });
    const parts = [
        new Attention({ "useScale": true, "causal": true }).connect(query),
        new Attention({ "scoreMode": "concat", "useScale": true, "mask": true, "dropout": 0.1 }).connect(query, memory, memory, allowed),
        new AdditiveAttention({ "mask": true }).connect(query, memory, allowed),
        new GroupQueryAttention({ "headDim": 2, "queryHeads": 4, "keyValueHeads": 2, "dropout": 0.1 }).connect(query, memory)
    ];
    const output = new gw.layers.Dense({ "units": 1 }).connect(new gw.layers.Concatenate().connect(...parts));
    const model = await gw.model.create({ "inputs": [query, memory, allowed], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
    const sample = (index) => ({
        "x": [new gw.data.Tensor(normals(12), [4, 3]), new gw.data.Tensor(normals(15), [5, 3]), new gw.data.Tensor([1, 1, 1, index % 2, 0], [5])],
        "y": new gw.data.Tensor([0.5, -0.5, 1, 0], [4, 1])
    });
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": 4 });
    for (let index = 0; index < 16; index++) {
        dataset.add(index);
    }
    const logs = await model.fit(dataset, { "epochs": 4 });
    assert.ok(logs.at(-1).losses.train[0] < logs[0].losses.train[0], "the loss falls");
    const inputs = [[normals(24), [2, 4, 3]], [normals(30), [2, 5, 3]], [[1, 0, 1, 1, 0, 1, 1, 1, 1, 1], [2, 5]]];
    const before = await predict(model, ...inputs);
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(await predict(loaded, ...inputs), before);
    await Promise.all([model.dispose(), loaded.dispose()]);
});
