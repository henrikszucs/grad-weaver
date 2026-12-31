// gw.layers.Nested (docs/plans/2026-12-31-nested-models.md, step 1), on the CPU, bit for bit: a
// model of one Nested layer predicts what the model it holds predicts, for every kind of network,
// at batches 1, 3 and 7; its summary lists the held model's layers under the layer's name; layers
// nested beside a new last layer predict and train as the same layers in one model; and fit() of a
// model of one Nested layer leaves every weight and average as the held model's own fit() does.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { NESTED_SIDE } from "../../../src/layers/nested/index.js";
import { inputsOf, KINDS, numbers, trainedModel } from "../../helpers/computation-models.js";
import { generationModel, STEPS, VOCABULARY } from "../../helpers/generation-models.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { nestedModel, predictionsOf, weightsOf } from "../../helpers/nested-models.js";
import { adversaries } from "../../helpers/phased-models.js";
import { batchesOf, disposeBatches, fitOn, modelOf, trainingState } from "../../helpers/training-loops.js";

const L = gw.layers;

// Which inputs of `model` a Nested layer over it takes.
const neededOf = (model) => model[NESTED_SIDE]({ "name": "probe" }).plan(null).inputs.map((input) => input.needed);

/** Asserts that a model of one Nested layer over `held` predicts as `held`, on inputsAt(batch). */
async function predictsAsHeld(held, inputsAt) {
    const outer = await nestedModel(held);
    const needed = neededOf(held);
    try {
        for (const batch of [1, 3, 7]) {
            const inputs = inputsAt(batch);
            const expected = await predictionsOf(held, inputs.map((tensor, position) => (needed[position] ? tensor : null)));
            const actual = await predictionsOf(outer, inputs.filter((_, position) => needed[position]));
            assert.equal(actual.length, expected.length);
            expected.forEach((values, output) => assertSameValues(actual[output], values, `batch ${batch}, output ${output}`));
            inputs.forEach((tensor) => tensor.dispose());
        }
    } finally {
        await outer.dispose();
    }
}

test("a model of one Nested layer predicts as the model it holds, bit for bit, for every kind of network", async () => {
    for (const kind of Object.keys(KINDS)) {
        const held = await trainedModel(kind);
        await predictsAsHeld(held, (batch) => inputsOf(kind, batch, 10 + batch));
        await held.dispose();
    }
    // A model with phases (its outputs, without the objectives' layers), and one that generates.
    const phased = await gw.model.create(adversaries());
    await predictsAsHeld(phased, (batch) => [new gw.data.Tensor(numbers(batch * 3, batch), [batch, 3]), new gw.data.Tensor(numbers(batch * 2, batch + 1), [batch, 2])]);
    await phased.dispose();
    const writer = await generationModel("attention");
    const tokens = (batch) => [new gw.data.Tensor(numbers(batch * STEPS, batch).map((value) => Math.abs(Math.round(value * 4)) % VOCABULARY), [batch, STEPS], { "dtype": "int32" })];
    await predictsAsHeld(writer, tokens);
    await writer.dispose();
});

test("its summary lists the held model's layers under the layer's name, with their shapes and weights", async () => {
    const held = await trainedModel("convolution");
    const outer = await nestedModel(held, {}, { "name": "backbone", "head": (layer) => new L.Dense({ "name": "head", "units": 2 }).connect(layer) });
    const inner = held.summary();
    const summary = outer.summary();
    const own = inner.layers.filter((layer) => layer.type !== "input");
    assert.equal(summary.layers[0].type, "input");
    assert.deepEqual(summary.layers.slice(1).map(({ name }) => name), [...own.map(({ name }) => `backbone/${name}`), "head"]);
    own.forEach((layer, index) => {
        const row = summary.layers[index + 1];
        assert.equal(row.type, layer.type);
        assert.deepEqual(row.outputShapes, layer.outputShapes);
        assert.equal(row.parameters, layer.parameters);
        assert.deepEqual(row.weights.map(({ name }) => name), layer.weights.map(({ name }) => `backbone/${name}`));
    });
    assert.equal(summary.parameters, inner.parameters + 3 * 2 + 2);
    // Every weight of the held model trains, but batch normalization's averages.
    assert.equal(summary.trainableParameters, inner.trainableParameters + 3 * 2 + 2);
    assert.match(String(summary), /backbone\/batchNormalization_\d+ +batchNormalization/);
    await Promise.all([held.dispose(), outer.dispose()]);
});

// A network of a Dense layer and batch normalization, named, its last layer `head` where given.
function bodyOf(head) {
    const input = new L.Input({ "name": "x", "shape": [6] });
    const normal = new L.BatchNormalization({ "name": "bn" }).connect(new L.Dense({ "name": "a", "units": 8, "activation": "tanh" }).connect(input));
    const top = new L.Dense({ "name": "b", "units": 5, "activation": "relu" }).connect(normal);
    return { "inputs": [input], "outputs": [head ? new L.Dense({ "name": "head", "units": 3 }).connect(top) : top] };
}

const adam = () => new gw.optimizers.Adam({ "learningRate": 0.01 });

// Batches of { x, y } for bodyOf(true): `count` of 4 samples.
function bodyBatches(count) {
    return Array.from({ "length": count }, (_, step) => ({
        "x": [new gw.data.Tensor(numbers(24, 50 + step), [4, 6])],
        "y": [new gw.data.Tensor(numbers(12, 70 + step), [4, 3])]
    }));
}

test("layers nested beside a new last layer predict and train as the same layers in one model, every variable bit for bit", async () => {
    const flat = await gw.model.create({ ...bodyOf(true), "losses": [new gw.losses.MeanSquaredError()], "optimizer": adam() });
    const held = await gw.model.create({ ...bodyOf(false), "losses": [new gw.losses.MeanSquaredError()], "optimizer": adam() });
    const start = await flat.getWeights();
    await held.setWeights(Object.fromEntries(Object.entries(start).filter(([name]) => !name.startsWith("head/"))));
    const outer = await nestedModel(held, {}, { "name": "body", "optimizer": adam(), "head": (layer) => new L.Dense({ "name": "head", "units": 3 }).connect(layer) });
    await outer.setWeights({ "head/kernel": start["head/kernel"], "head/bias": start["head/bias"] });
    Object.values(start).forEach((tensor) => tensor.dispose());
    const x = new gw.data.Tensor(numbers(42, 3), [7, 6]);
    assertSameValues((await predictionsOf(outer, x))[0], (await predictionsOf(flat, x))[0], "prediction");
    const batches = bodyBatches(3);
    const before = await weightsOf(flat);
    await fitOn(flat, batches);
    const after = await weightsOf(flat);
    assert.ok(Object.keys(before).every((name) => before[name].some((value, index) => value !== after[name][index])), "every variable changes");
    await fitOn(outer, batches);
    const [mine, theirs] = [await trainingState(flat), await trainingState(outer)];
    assert.equal(theirs.step, mine.step);
    const renamed = (name) => {
        const weight = (each) => (each.startsWith("head/") ? each : `body/${each}`);
        const named = name.startsWith("optimizer/") ? `optimizer/${weight(name.slice("optimizer/".length))}` : weight(name);
        return named in theirs.variables ? named : name;
    };
    for (const [name, values] of Object.entries(mine.variables)) {
        assert.ok(renamed(name) in theirs.variables, `no ${renamed(name)}`);
        assertSameValues(theirs.variables[renamed(name)], values, name);
    }
    assertSameValues((await predictionsOf(outer, x))[0], (await predictionsOf(flat, x))[0], "prediction after training");
    disposeBatches(batches);
    x.dispose();
    await Promise.all([flat.dispose(), held.dispose(), outer.dispose()]);
});

test("fit() of a model of one Nested layer leaves every weight and average as the held model's own fit(), with SGD and Adam", async () => {
    const optimizers = { "sgd": () => new gw.optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9 }), adam };
    for (const kind of [...Object.keys(KINDS), "regularized", "shared"]) {
        for (const [name, optimizer] of Object.entries(optimizers)) {
            const held = await modelOf(kind, { "optimizer": optimizer() });
            const outer = await nestedModel(held, {}, { "optimizer": optimizer() });
            const batches = await batchesOf(held, kind);
            const before = await weightsOf(held);
            await fitOn(held, batches);
            await fitOn(outer, batches);
            const [expected, actual] = [await weightsOf(held), await weightsOf(outer)];
            assert.ok(Object.entries(before).every(([weight, values]) => values.some((value, index) => value !== expected[weight][index])), `${kind}, ${name}: every weight trains`);
            assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).map((each) => `held/${each}`).sort());
            for (const [weight, values] of Object.entries(expected)) {
                assertSameValues(actual[`held/${weight}`], values, `${kind}, ${name}: ${weight}`);
            }
            disposeBatches(batches);
            await Promise.all([held.dispose(), outer.dispose()]);
        }
    }
});
