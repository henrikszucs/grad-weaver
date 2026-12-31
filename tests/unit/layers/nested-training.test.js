// What a Nested layer trains, and how (docs/plans/done/2026-12-31-nested-models.md, step 1), on the
// CPU, bit for bit: frozen, its weights stay as they were, and its averages too in its inference
// pass or as the held model's training pass updates them in its training pass; a cut by layer
// names; `trainable` as a function, a weight the held model froze trained, a narrow one given a
// master; share(); a model nested in a nested model, and one nested twice; the held model's terms
// of the objective; the second stage of fine-tuning; the held model left as it was, and read after
// a fit() of it that runs.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { inputsOf, numbers, trainedModel } from "../../helpers/computation-models.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { nestedModel, predictionsOf, weightsOf } from "../../helpers/nested-models.js";
import { disposeBatches, fitOn, modelOf } from "../../helpers/training-loops.js";

const L = gw.layers;
const mse = () => new gw.losses.MeanSquaredError();
const sgd = () => new gw.optimizers.SGD({ "learningRate": 0.1 });

// A model of named layers: x [6] -> Dense "a" -> BatchNormalization "bn" -> Dropout "drop" (where
// asked) -> Dense "b" [5] -> Dense "c" [3] (where asked).
function namedModel({ frozen = [], dropout = false, last = "c", compile = {} } = {}) {
    const input = new L.Input({ "name": "x", "shape": [6] });
    let value = new L.BatchNormalization({ "name": "bn", "trainable": !frozen.includes("bn") }).connect(new L.Dense({ "name": "a", "units": 8, "activation": "tanh", "trainable": !frozen.includes("a") }).connect(input));
    if (dropout) {
        value = new L.Dropout({ "name": "drop", "rate": 0.25 }).connect(value);
    }
    value = new L.Dense({ "name": "b", "units": 5, "activation": "relu", "trainable": !frozen.includes("b") }).connect(value);
    if (last === "c") {
        value = new L.Dense({ "name": "c", "units": 3 }).connect(value);
    }
    return gw.model.create({ "inputs": [input], "outputs": [value], "losses": [mse()], "optimizer": sgd(), compile });
}

// `count` batches of 4 samples of x [6] and targets of `units`.
const batchesOf = (count, units, seed = 1) => Array.from({ "length": count }, (_, step) => ({
    "x": [new gw.data.Tensor(numbers(24, seed + step), [4, 6])],
    "y": [new gw.data.Tensor(numbers(4 * units, seed + 50 + step), [4, units])]
}));
// A layer of a weight kept in bfloat16.
class Narrow extends L.Layer {
    build([shape]) {
        this.w = this.addVariable("w", [shape.at(-1), 4], { "dtype": "bfloat16", "initializer": new gw.initializers.GlorotUniform() });
    }

    call([x], ops) {
        return ops.cast(ops.matmul(ops.cast(x, "bfloat16"), ops.read(this.w)), "float32");
    }
}

const head = (units = 2, name = "head") => (layer) => new L.Dense({ name, units }).connect(layer);
const changed = (before, after) => before.some((value, index) => value !== after[index]);

test("frozen, its weights stay; in its inference pass its averages too, in its training pass they update as the held model's do", async () => {
    const held = await namedModel();
    const start = await weightsOf(held);
    assert.equal(new L.Nested({ "model": held, "trainable": false }).training, false);
    assert.equal(new L.Nested({ "model": held }).training, true);
    assert.equal(new L.Nested({ "model": held, "trainable": () => true }).training, true);
    const frozen = await nestedModel(held, { "trainable": false }, { "head": head() });
    const batches = batchesOf(2, 2);
    await fitOn(frozen, batches);
    const kept = await weightsOf(frozen);
    for (const [name, values] of Object.entries(start)) {
        assertSameValues(kept[`held/${name}`], values, name);
    }
    // Its training pass: batch normalization on the batch, its averages updated as the held
    // model's own training step updates them (from the same weights, on the same batch).
    const updating = await nestedModel(held, { "trainable": false, "training": true }, { "head": head() });
    const [one] = batchesOf(1, 2, 9);
    await fitOn(updating, [one]);
    await fitOn(held, [{ "x": one.x, "y": [new gw.data.Tensor(numbers(12, 3), [4, 3])] }]);
    const [after, own] = [await weightsOf(updating), await weightsOf(held)];
    for (const name of ["bn/movingMean", "bn/movingVariance"]) {
        assert.ok(changed(start[name], own[name]), name);
        assertSameValues(after[`held/${name}`], own[name], name);
    }
    assertSameValues(after["held/a/kernel"], start["a/kernel"], "a frozen weight");
    disposeBatches([...batches, one]);
    await Promise.all([held.dispose(), frozen.dispose(), updating.dispose()]);
});

test("outputs: the held model cut after layers named as its summary() lists them, the layers after the cut leaving no weight", async () => {
    const held = await namedModel({ "dropout": true });
    const upTo = await namedModel({ "last": "none" });
    const weights = await held.getWeights();
    await upTo.setWeights(Object.fromEntries(Object.entries(weights).filter(([name]) => !name.startsWith("c/"))));
    Object.values(weights).forEach((tensor) => tensor.dispose());
    const cut = await nestedModel(held, { "outputs": ["b"] });
    assert.deepEqual(Object.keys(await weightsOf(cut)).sort(), ["held/a/bias", "held/a/kernel", "held/b/bias", "held/b/kernel", "held/bn/beta", "held/bn/gamma", "held/bn/movingMean", "held/bn/movingVariance"]);
    const x = new gw.data.Tensor(numbers(30, 4), [5, 6]);
    assertSameValues((await predictionsOf(cut, x))[0], (await predictionsOf(upTo, x))[0], "cut after b");
    // Two layers, their outputs in the order named.
    const two = await nestedModel(held, { "outputs": ["b", "a"] });
    const [afterB, afterA] = await predictionsOf(two, [x]);
    assertSameValues(afterB, (await predictionsOf(upTo, x))[0], "b");
    assert.equal(afterA.length, 5 * 8);
    await assert.rejects(nestedModel(held, { "outputs": ["nope"] }), /Layer "held": the model it holds has no layer named "nope"\. Its layers, as its summary\(\) lists them: "a", "bn", "drop", "b", "c"\./);
    await assert.rejects(nestedModel(held, { "outputs": ["drop"] }), /Layer "held": layer "drop" of the model it holds calculates nothing in its inference pass \(as a Dropout layer at inference\)/);
    x.dispose();
    await Promise.all([held.dispose(), upTo.dispose(), cut.dispose(), two.dispose()]);
});

test("trainable as a function: the weights it names train, a weight the held model froze among them; a narrow one gets a master", async () => {
    const held = await namedModel({ "frozen": ["a", "bn"] });
    const asked = [];
    const outer = await nestedModel(held, { "trainable": (name) => asked.push(name) > 0 && (name.startsWith("a/") || name.startsWith("bn/")) });
    // Asked of every weight it could train, not of batch normalization's averages.
    assert.deepEqual(asked.sort(), ["a/bias", "a/kernel", "b/bias", "b/kernel", "bn/beta", "bn/gamma", "c/bias", "c/kernel"]);
    const before = await weightsOf(outer);
    const batches = batchesOf(2, 3);
    await fitOn(outer, batches);
    const after = await weightsOf(outer);
    for (const name of Object.keys(before)) {
        const trains = /^held\/(a|bn)\/(kernel|bias|gamma|beta)$/.test(name);
        assert.equal(changed(before[name], after[name]), trains, name);
    }
    // A weight kept in bfloat16 without a master, its layer frozen, is given one where it trains.
    const input = new L.Input({ "name": "x", "shape": [6] });
    const narrow = await gw.model.create({ "inputs": [input], "outputs": [new Narrow({ "name": "a", "trainable": false }).connect(input)], "losses": [mse()], "optimizer": sgd() });
    const graph = narrow[INTERNALS]().built.graph;
    assert.deepEqual([graph.getVariable("a/w").dtype, graph.getVariable("a/w").masterDType], ["bfloat16", "bfloat16"]);
    const thawed = await nestedModel(narrow, { "trainable": true });
    const copy = thawed[INTERNALS]().built.graph.getVariable("held/a/w");
    assert.deepEqual([copy.dtype, copy.masterDType, copy.trainable], ["bfloat16", "float32", true]);
    const x = new gw.data.Tensor(numbers(24, 5), [4, 6], { "dtype": "float32" });
    assertSameValues((await predictionsOf(thawed, x))[0], (await predictionsOf(narrow, x))[0], "a narrow weight read through its master");
    disposeBatches(batches);
    x.dispose();
    await Promise.all([held.dispose(), outer.dispose(), narrow.dispose(), thawed.dispose()]);
});

test("share(): the nodes of one Nested layer use its weights, draw numbers of their own, and chain the averages' updates", async () => {
    const network = (nodeOf) => {
        const [left, right] = [new L.Input({ "name": "left", "shape": [6] }), new L.Input({ "name": "right", "shape": [6] })];
        const [one, two] = nodeOf(left, right);
        return { "inputs": [left, right], "outputs": [new L.Dense({ "name": "head", "units": 2 }).connect(new L.Concatenate({ "name": "both" }).connect(one, two))], "losses": [mse()], "optimizer": sgd() };
    };
    const flat = await gw.model.create(network((left, right) => {
        const [dense, normal] = [new L.Dense({ "name": "a", "units": 8, "activation": "tanh" }), new L.BatchNormalization({ "name": "bn" })];
        return [normal.connect(dense.connect(left)), normal.share().connect(dense.share().connect(right))];
    }));
    const held = await namedModel({ "last": "bn" });
    const start = await flat.getWeights();
    await held.setWeights(Object.fromEntries(Object.entries(start).filter(([name]) => !name.startsWith("head/"))), { "strict": false });
    const layer = new L.Nested({ "name": "body", "model": held, "outputs": ["bn"] });
    const outer = await gw.model.create(network((left, right) => [layer.connect(left), layer.share({ "name": "twin" }).connect(right)]));
    await outer.setWeights({ "head/kernel": start["head/kernel"], "head/bias": start["head/bias"] });
    Object.values(start).forEach((tensor) => tensor.dispose());
    const batches = [{ "x": [new gw.data.Tensor(numbers(24, 1), [4, 6]), new gw.data.Tensor(numbers(24, 2), [4, 6])], "y": [new gw.data.Tensor(numbers(8, 3), [4, 2])] }];
    await fitOn(flat, batches);
    await fitOn(outer, batches);
    const [mine, theirs] = [await weightsOf(flat), await weightsOf(outer)];
    for (const [name, values] of Object.entries(mine)) {
        assertSameValues(theirs[name.startsWith("head/") ? name : `body/${name}`], values, name);
    }
    // With dropout, each node draws from streams of its own.
    const dropping = await namedModel({ "dropout": true });
    const shared = new L.Nested({ "name": "body", "model": dropping });
    const twice = await gw.model.create(network((left, right) => [shared.connect(left), shared.share({ "name": "twin" }).connect(right)]));
    const streams = new Set(twice[INTERNALS]().built.graph.nodes.filter((node) => node.op === "randomUniform").map((node) => node.attrs.stream));
    assert.ok(streams.has("body:random0") && streams.has("twin:random0"), [...streams].join(", "));
    disposeBatches(batches);
    await Promise.all([flat.dispose(), held.dispose(), outer.dispose(), dropping.dispose(), twice.dispose()]);
});

test("a model nested in a nested model, and one model nested by two layers, each with weights of its own", async () => {
    const held = await trainedModel("dense");
    const middle = await nestedModel(held, {}, { "name": "inner" });
    const outer = await nestedModel(middle, {}, { "name": "outer" });
    const weights = await weightsOf(outer);
    assert.deepEqual(Object.keys(weights).sort(), Object.keys(await weightsOf(held)).map((name) => `outer/inner/${name}`).sort());
    assert.ok(outer.summary().layers.slice(1).every(({ name }) => name.startsWith("outer/inner/")));
    const inputs = inputsOf("dense", 3, 8);
    assertSameValues((await predictionsOf(outer, inputs))[0], (await predictionsOf(held, inputs))[0], "twice nested");
    // Two layers over one model: two copies of its weights, trained apart.
    const input = new L.Input({ "name": "x", "shape": [6] });
    const [first, second] = ["first", "second"].map((name) => new L.Nested({ name, "model": held }).connect(input));
    const both = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "name": "h1", "units": 1 }).connect(first), new L.Dense({ "name": "h2", "units": 1 }).connect(second)], "losses": [mse(), mse()], "optimizer": sgd() });
    const batches = [{ "x": [new gw.data.Tensor(numbers(24, 3), [4, 6])], "y": [new gw.data.Tensor(numbers(4, 4), [4, 1]), new gw.data.Tensor(numbers(4, 5), [4, 1])] }];
    await fitOn(both, batches);
    const trained = await weightsOf(both);
    const names = Object.keys(await weightsOf(held));
    assert.ok(names.every((name) => `first/${name}` in trained && `second/${name}` in trained));
    assert.ok(names.some((name) => changed(trained[`first/${name}`], trained[`second/${name}`])), "the two copies train apart");
    disposeBatches(batches);
    inputs.forEach((tensor) => tensor.dispose());
    await Promise.all([held.dispose(), middle.dispose(), outer.dispose(), both.dispose()]);
});

test("the held model's regularizers and terms of its own are kept where what they read trains, left out where frozen", async () => {
    const held = await modelOf("regularized");
    const extras = (model) => model[INTERNALS]().built.parts.extraLosses.length;
    assert.equal(extras(held), 3);
    const kernel = Object.keys(await weightsOf(held)).find((name) => name.endsWith("/kernel"));
    const cases = [[{ "trainable": true }, 3], [{ "trainable": false }, 0], [{ "trainable": (name) => name === kernel }, 1]];
    for (const [options, count] of cases) {
        const outer = await nestedModel(held, options, { "head": head() });
        assert.equal(extras(outer), count, String(options.trainable));
        await outer.dispose();
    }
    await held.dispose();
});

test("the second stage: a model nested again trains every weight it could, its averages kept in its inference pass", async () => {
    const held = await trainedModel("convolution");
    const first = await nestedModel(held, { "trainable": false }, { "name": "backbone", "head": head(3) });
    const batches = [{ "x": inputsOf("convolution", 4, 6), "y": [new gw.data.Tensor(numbers(12, 7), [4, 3])] }];
    await fitOn(first, batches);
    const second = await nestedModel(first, { "training": false }, { "name": "tuned" });
    assert.equal(second.summary().trainableParameters, held.summary().trainableParameters + first.summary().trainableParameters);
    const before = await weightsOf(second);
    await fitOn(second, batches);
    const after = await weightsOf(second);
    for (const name of Object.keys(before)) {
        assert.equal(changed(before[name], after[name]), !/moving(Mean|Variance)$/.test(name), name);
    }
    disposeBatches(batches);
    await Promise.all([held.dispose(), first.dispose(), second.dispose()]);
});

test("the held model stays as it was, and a model that holds it is created after a fit() of it that runs", async () => {
    const held = await trainedModel("dense");
    const start = await weightsOf(held);
    const outer = await nestedModel(held);
    const batches = [{ "x": inputsOf("dense", 4, 2), "y": [new gw.data.Tensor(numbers(12, 3), [4, 3])] }];
    await fitOn(outer, batches);
    for (const [name, values] of Object.entries(await weightsOf(held))) {
        assertSameValues(values, start[name], name);
    }
    // Its weights are read in its call queue, after the fit() called before.
    const [x, y] = [await batches[0].x[0].data(), await batches[0].y[0].data()];
    const dataset = new gw.data.Dataset(async (k) => ({ "x": new gw.data.Tensor(x.slice(k * 6, k * 6 + 6), [6]), "y": new gw.data.Tensor(y.slice(k * 3, k * 3 + 3), [3]) }), { "batch": 4 });
    dataset.add(0, 1, 2, 3);
    const fitting = held.fit(dataset, { "epochs": 1 });
    const later = await nestedModel(held);
    await fitting;
    const [trained, copied] = [await weightsOf(held), await weightsOf(later)];
    for (const [name, values] of Object.entries(trained)) {
        assert.ok(changed(start[name], values), name);
        assertSameValues(copied[`held/${name}`], values, name);
    }
    disposeBatches(batches);
    await Promise.all([held.dispose(), outer.dispose(), later.dispose()]);
});
