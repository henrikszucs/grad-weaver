// The layers for sequences: MultiHeadAttention, PositionEmbedding and Add, their values against a
// calculation by hand, what they refuse, and a small Transformer that learns, saves and loads.
// (Dense on sequences and the batched matmul under attention are tested with the ops.)

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { Random } from "../src/core/random.js";
import { run } from "../src/core/runtime/interpreter.js";
import { VariableStore } from "../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { buildModel, RANDOM_STEP } from "../src/model/build/index.js";
import { assertClose } from "./helpers.js";

const { Add, Dense, Embedding, Input, LayerNormalization, MultiHeadAttention, PositionEmbedding } = gw.layers;

/**
 * One MultiHeadAttention named "attention" on inputs of `shapes` (without the batch dimension).
 * evaluate() runs its inference pass, or its training pass, on samples given as flat arrays;
 * weight() reads a variable of the layer by its short name ("query/kernel").
 */
function attention(options, shapes) {
    const inputs = shapes.map((shape) => new Input({ shape }));
    const layer = new MultiHeadAttention({ "name": "attention", ...options }).connect(...inputs);
    const built = buildModel({ inputs, "outputs": [layer], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const store = new VariableStore(built.graph);
    return {
        "weight": (name) => Array.from(store.get(`attention/${name}`).data),
        evaluate(samples, batch, { training = false, step = 0 } = {}) {
            const feeds = Object.fromEntries(built.inputNames.map((name, index) => [name, new Tensor(samples[index], [batch, ...shapes[index]])]));
            if (built.graph.inputs.has(RANDOM_STEP)) {
                feeds[RANDOM_STEP] = new Tensor([step], [], { "dtype": "uint32" });
            }
            const fetch = (training ? built.parts.outputs.training : built.parts.outputs.inference)[0];
            const [output] = run(built.graph, { feeds, "fetches": [fetch], "variables": store, "assign": [] });
            const result = { "shape": [...output.shape], "values": Array.from(output[VALUES]) };
            [output, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
            return result;
        },
        "release": () => built.release()
    };
}

// --- A calculation by hand, in doubles --------------------------------------------------------

const rowsOf = (values, rows, columns) => Array.from({ "length": rows }, (_, row) => values.slice(row * columns, (row + 1) * columns));
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);

function project(rows, { kernel, bias }, units) {
    return rows.map((row) => Array.from({ "length": units }, (_, unit) => row.reduce((sum, value, index) => sum + value * kernel[index * units + unit], bias ? bias[unit] : 0)));
}

function byHand({ query, value, key }, weights, { heads, keyDim, valueDim, units, causal = false }) {
    const queries = project(query, weights.query, heads * keyDim);
    const keys = project(key, weights.key, heads * keyDim);
    const values = project(value, weights.value, heads * valueDim);
    const joined = query.map(() => []);
    for (let head = 0; head < heads; head++) {
        const part = (row, size) => row.slice(head * size, (head + 1) * size);
        queries.forEach((row, step) => {
            const scores = keys.map((other, position) => (causal && position > step ? -Infinity : dot(part(row, keyDim), part(other, keyDim)) / Math.sqrt(keyDim)));
            const largest = Math.max(...scores);
            const exps = scores.map((score) => Math.exp(score - largest));
            const total = exps.reduce((a, b) => a + b);
            for (let column = 0; column < valueDim; column++) {
                joined[step].push(exps.reduce((sum, weight, position) => sum + (weight / total) * part(values[position], valueDim)[column], 0));
            }
        });
    }
    return project(joined, weights.output, units);
}

test("MultiHeadAttention: self-attention, attention to other sequences, and the causal mask, as calculated by hand", () => {
    const random = new Random(5, "attention");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const biased = { "biasInitializer": new gw.initializers.RandomUniform({ "min": -0.5, "max": 0.5 }) };
    const cases = [
        [{ "heads": 2, "keyDim": 3, ...biased }, [[4, 5]]],
        [{ "heads": 3, "keyDim": 2, "valueDim": 4, "outputDim": 6, ...biased }, [[4, 5], [6, 3]]],
        [{ "heads": 1, "keyDim": 4, "useBias": false }, [[3, 2], [5, 2], [5, 7]]],
        [{ "heads": 2, "keyDim": 3, "causal": true, ...biased }, [[4, 5]]],
        [{ "heads": 2, "keyDim": 2, "causal": true }, [[3, 4], [5, 4]]]
    ];
    for (const [options, shapes] of cases) {
        const model = attention(options, shapes);
        const batch = 2;
        const samples = shapes.map(([length, features]) => numbers(batch * length * features));
        const units = options.outputDim ?? shapes[0][1];
        const result = model.evaluate(samples, batch);
        assert.deepEqual(result.shape, [batch, shapes[0][0], units]);
        const weights = Object.fromEntries(["query", "key", "value", "output"].map((name) => [name, {
            "kernel": model.weight(`${name}/kernel`),
            "bias": options.useBias === false ? null : model.weight(`${name}/bias`)
        }]));
        const expected = [];
        for (let sample = 0; sample < batch; sample++) {
            const [query, value = query, key = value] = shapes.map(([length, features], index) => rowsOf(samples[index].slice(sample * length * features, (sample + 1) * length * features), length, features));
            expected.push(...byHand({ query, value, key }, weights, { "valueDim": options.keyDim, ...options, units }).flat());
        }
        assertClose(result.values, expected, 1e-5);
        model.release();
    }
});

test("a causal MultiHeadAttention does not look ahead", () => {
    const random = new Random(6, "causal");
    const model = attention({ "heads": 2, "keyDim": 3, "causal": true }, [[5, 4]]);
    const x = Array.from({ "length": 20 }, () => random.normal());
    const before = model.evaluate([x], 1).values;
    // Steps 3 and 4 change: steps 0 to 2 see none of it, exactly.
    const after = model.evaluate([x.map((value, index) => (index >= 12 ? value + 10 : value))], 1).values;
    assert.deepEqual(after.slice(0, 12), before.slice(0, 12));
    assert.notDeepEqual(after.slice(12), before.slice(12));
    model.release();
});

test("MultiHeadAttention drops attention weights while training only, as its seed and the step say", () => {
    const random = new Random(7, "attention dropout");
    const x = Array.from({ "length": 40 }, () => random.normal());
    const dropping = attention({ "heads": 2, "keyDim": 3, "dropout": 0.5, "seed": 7 }, [[4, 5]]);
    const plain = attention({ "heads": 2, "keyDim": 3 }, [[4, 5]]);
    const inference = dropping.evaluate([x], 2);
    // The same name and seeds give the same weights: without dropout, the results are equal.
    assert.deepEqual(inference.values, plain.evaluate([x], 2).values);
    assert.deepEqual(plain.evaluate([x], 2, { "training": true }).values, inference.values);
    const first = dropping.evaluate([x], 2, { "training": true, "step": 0 });
    assert.deepEqual(dropping.evaluate([x], 2, { "training": true, "step": 0 }).values, first.values);
    assert.notDeepEqual(first.values, inference.values);
    assert.notDeepEqual(dropping.evaluate([x], 2, { "training": true, "step": 1 }).values, first.values);
    dropping.release();
    plain.release();
});

test("MultiHeadAttention, PositionEmbedding and Add refuse what they cannot use", async () => {
    assert.throws(() => new MultiHeadAttention({ "heads": 0, "keyDim": 2 }), /"heads" must be a positive integer/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2 }), /"keyDim" must be a positive integer/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2, "keyDim": 2, "outputDim": 1.5 }), /"outputDim" must be a positive integer/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2, "keyDim": 2, "dropout": 1 }), /"dropout" must be a number from 0 up to/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2, "keyDim": 2, "kernelInitializer": {} }), /"kernelInitializer" must be an initializer/);
    assert.throws(() => new PositionEmbedding({ "embeddingsInitializer": 3 }), /"embeddingsInitializer" must be an initializer/);
    assert.match(new MultiHeadAttention({ "heads": 1, "keyDim": 1 }).name, /^multiHeadAttention_\d+$/);
    assert.match(new PositionEmbedding().name, /^positionEmbedding_\d+$/);
    assert.match(new Add().name, /^add_\d+$/);

    const create = (inputs, output) => gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const flat = new Input({ "shape": [5] });
    await assert.rejects(create([flat], new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "flat" }).connect(flat)), /"flat" takes sequences \[batch, steps, features\], but got an input of \[5\]/);
    const query = new Input({ "shape": [4, 5] });
    const value = new Input({ "shape": [6, 3] });
    const key = new Input({ "shape": [5, 3] });
    await assert.rejects(create([query, value, key], new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "mismatch" }).connect(query, value, key)), /"mismatch": the key and the value need one number of positions, but have 5 and 6/);
    const many = [4, 4, 4, 4].map(() => new Input({ "shape": [2, 2] }));
    await assert.rejects(create(many, new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "many" }).connect(...many)), /"many" takes one to three inputs/);
    const ints = new Input({ "shape": [3, 2], "dtype": "int32" });
    await assert.rejects(create([ints], new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "ints" }).connect(ints)), /"ints" takes float sequences/);
    const vector = new Input({ "shape": [3] });
    await assert.rejects(create([vector], new PositionEmbedding({ "name": "vector" }).connect(vector)), /"vector" takes sequences/);
    const single = new Input({ "shape": [3] });
    await assert.rejects(create([single], new Add({ "name": "single" }).connect(single)), /"single" adds up two or more inputs/);
});

// Starting values 0, 1, 2, ...
class Counting extends gw.initializers.Initializer {
    initialize(shape) {
        return Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, (_, index) => index);
    }
}

test("PositionEmbedding adds row i of its table to step i, and Add sums its inputs", async () => {
    const steps = new Input({ "shape": [3, 2] });
    const positions = new PositionEmbedding({ "embeddingsInitializer": new Counting() }).connect(steps);
    const sum = new Add().connect(positions, steps, steps);
    const model = await gw.model.create({ "inputs": [steps], "outputs": [positions, sum], "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.1 }) });
    assert.deepEqual(positions.positions.shape, [3, 2]);
    const input = new gw.data.Tensor([10, 20, 30, 40, 50, 60, 1, 1, 1, 1, 1, 1], [2, 3, 2]);
    const [placed, summed] = await model.predict([input]);
    assert.deepEqual(Array.from(await placed.data()), [10, 21, 32, 43, 54, 65, 1, 2, 3, 4, 5, 6]);
    assert.deepEqual(Array.from(await summed.data()), [30, 61, 92, 123, 154, 185, 3, 4, 5, 6, 7, 8]);
    [placed, summed].forEach((tensor) => tensor.dispose());
    // The table trains: with zeros in and ones as targets, each row moves towards 1 - row.
    const dataset = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor(new Float32Array(6), [3, 2]), "y": [new gw.data.Tensor(new Float32Array(6).fill(1), [3, 2]), new gw.data.Tensor(new Float32Array(6), [3, 2])] }), { "batch": 2 });
    dataset.add(0, 1);
    await model.fit(dataset, { "epochs": 3 });
    const zeros = new gw.data.Tensor(new Float32Array(6), [1, 3, 2]);
    const [moved] = await model.predict([zeros]);
    const table = Array.from(await moved.data());
    assert.ok(table[0] > 0 && table[5] < 5, `the table moved towards 1: ${table}`);
    [input, zeros, moved].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

// --- A small Transformer ----------------------------------------------------------------------

const VOCABULARY = 5;
const STEPS = 8;

// Token t of a sequence is to be predicted from token t - 2, which only attention can see: each
// step's other layers see that step alone. The first two steps are always class 0.
function copyTask(count, seed) {
    const random = new Random(seed, "copy task");
    const dataset = new gw.data.Dataset(async (tokens) => {
        const target = new Float32Array(STEPS * VOCABULARY);
        tokens.forEach((_, step) => {
            target[step * VOCABULARY + (step < 2 ? 0 : tokens[step - 2])] = 1;
        });
        return { "x": new gw.data.Tensor(tokens, [STEPS], { "dtype": "int32" }), "y": new gw.data.Tensor(target, [STEPS, VOCABULARY]) };
    }, { "batch": 32, "shuffle": true, "seed": seed });
    for (let i = 0; i < count; i++) {
        dataset.add(Array.from({ "length": STEPS }, () => random.below(VOCABULARY)));
    }
    return dataset;
}

// Embedding and positions, a causal attention block with a residual connection and layer
// normalization, and a Dense layer on every step that gives the scores of the next token.
async function transformer(optimizer = new gw.optimizers.AdamW({ "learningRate": 0.01 })) {
    const tokens = new Input({ "shape": [STEPS], "dtype": "int32" });
    const embedded = new PositionEmbedding().connect(new Embedding({ "inputDim": VOCABULARY, "outputDim": 16 }).connect(tokens));
    const attended = new MultiHeadAttention({ "heads": 2, "keyDim": 8, "causal": true }).connect(embedded);
    const block = new LayerNormalization().connect(new Add().connect(embedded, attended));
    const hidden = new Dense({ "units": 32, "activation": "relu" }).connect(block);
    const scores = new Dense({ "units": VOCABULARY }).connect(new Add().connect(block, new Dense({ "units": 16 }).connect(hidden)));
    return gw.model.create({
        "inputs": [tokens],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        optimizer
    });
}

test("a small Transformer learns what only attention can see: the token two steps back", async () => {
    const model = await transformer();
    const history = await model.fit(copyTask(512, 1), { "epochs": 25 });
    const accuracy = history.at(-1).metrics.train[0];
    assert.ok(accuracy > 0.95, `accuracy ${accuracy} after training`);
    const test = await model.evaluate(copyTask(128, 2));
    assert.ok(test.metrics[0] > 0.95, `accuracy ${test.metrics[0]} on new sequences`);
    await model.dispose();
});

test("a model with attention saves and loads, and predicts the same", async () => {
    const model = await transformer();
    await model.fit(copyTask(64, 3), { "epochs": 1 });
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk));
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    chunks.reduce((offset, chunk) => {
        bytes.set(chunk, offset);
        return offset + chunk.length;
    }, 0);
    const loaded = await gw.model.load(bytes);
    const probe = new gw.data.Tensor([0, 1, 2, 3, 4, 0, 1, 2, 4, 4, 3, 3, 2, 2, 1, 1], [2, STEPS], { "dtype": "int32" });
    const [before, after] = [await model.predict(probe), await loaded.predict(probe)];
    assert.deepEqual(Array.from(await after.data()), Array.from(await before.data()));
    [probe, before, after].forEach((tensor) => tensor.dispose());
    await Promise.all([model.dispose(), loaded.dispose()]);
});
