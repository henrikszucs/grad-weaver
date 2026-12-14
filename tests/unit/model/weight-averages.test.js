// The running averages of a model's weights (an optimizer's `ema`, src/model/build/average.js)
// and reading them in the place of the weights (src/model/averages.js): options.weights "average"
// of predict(), evaluate() and getWeights(), and export()'s `average`. The averages follow their
// formula bit for bit and leave training as it was; a checkpoint keeps them; the training step
// agrees with the interpreter; phases and accumulated gradients keep them too.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertSameValues, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;
const DECAY = 0.9;
const device = await CPU.module.createDevice({ "resource": "test-device" });

function network(optimizer) {
    const x = new L.Input({ "shape": [3] });
    const y = new L.Dense({ "units": 2, "name": "out" }).connect(new L.Dense({ "units": 4, "activation": "tanh", "name": "hidden" }).connect(x));
    return { "inputs": [x], "outputs": [y], "losses": [new gw.losses.MeanSquaredError()], optimizer };
}

const averaging = (options = {}) => new gw.optimizers.Adam({ "learningRate": 0.05, "ema": { "decay": DECAY }, ...options });

// Batches of two samples: `count` of them, from `first`.
function dataset(count = 3, first = 0) {
    const samples = new gw.data.Dataset(async (index) => ({ "x": new gw.data.Tensor([index / 3, 1, -index], [3]), "y": new gw.data.Tensor([Math.sin(index), 1], [2]) }), { "batch": 2 });
    samples.add(...Array.from({ "length": 2 * count }, (_, index) => 2 * first + index));
    return samples;
}

async function weightsOf(model, weights = "declared") {
    const tensors = await model.getWeights({ weights });
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        values[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return values;
}

function assertSameWeights(actual, expected, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const name of Object.keys(expected)) {
        assertSameValues(actual[name], expected[name], `${label}: ${name}`);
    }
}

async function predicted(model, options) {
    const x = new gw.data.Tensor([1, 2, 3, -1, 0, 0.5], [2, 3]);
    const y = await model.predict(x, options);
    const values = Array.from(await y.data());
    x.dispose();
    y.dispose();
    return values;
}

test("the averages follow their formula bit for bit, start as the weights, and leave training as it was", async () => {
    const model = await gw.model.create(network(averaging()));
    const plain = await gw.model.create(network(new gw.optimizers.Adam({ "learningRate": 0.05 })));
    // Before any update an average is the weight.
    assertSameWeights(await weightsOf(model, "average"), await weightsOf(model), "before training");
    let expected = null;
    for (let step = 0; step < 5; step++) {
        await model.fit(dataset(1, step), { "epochs": 1 });
        await plain.fit(dataset(1, step), { "epochs": 1 });
        const weights = await weightsOf(model);
        // In float32, as the step calculates: decay · average + (1 - decay) · weight.
        expected = expected === null ? weights : Object.fromEntries(Object.entries(weights).map(([name, values]) => [name,
            values.map((value, index) => Math.fround(Math.fround(expected[name][index] * Math.fround(DECAY)) + Math.fround(value * Math.fround(1 - DECAY))))]));
        assertSameWeights(await weightsOf(model, "average"), expected, `after step ${step + 1}`);
    }
    assertSameWeights(await weightsOf(model), await weightsOf(plain), "the weights of a model without averages");
    assert.notDeepEqual(await weightsOf(model, "average"), await weightsOf(model));
    await Promise.all([model, plain].map((each) => each.dispose()));
});

test("predict(), evaluate() and export() read the averages as a model whose weights they are", async () => {
    const model = await gw.model.create(network(averaging()));
    await model.fit(dataset(), { "epochs": 3 });
    const averages = await model.getWeights({ "weights": "average" });
    const twin = await gw.model.create(network(new gw.optimizers.SGD()));
    await twin.setWeights(averages);
    Object.values(averages).forEach((tensor) => tensor.dispose());

    assertSameValues(await predicted(model, { "weights": "average" }), await predicted(twin), "predict()");
    assert.notDeepEqual(await predicted(model, { "weights": "average" }), await predicted(model));
    assertSameValues((await model.evaluate(dataset(), { "weights": "average" })).losses, (await twin.evaluate(dataset())).losses, "evaluate()");

    const exported = await gw.model.import(await exportBytes(model, { "average": true }));
    assertSameValues(await predicted(exported), await predicted(twin), "a file of the averages");
    const whole = await gw.model.import(await exportBytes(model));
    assertSameValues(await predicted(whole), await predicted(model), "a file of the weights");
    // A model file holds no averages: they start again from its weights.
    assertSameWeights(await weightsOf(whole, "average"), await weightsOf(whole), "loaded without a checkpoint");
    await Promise.all([model, twin, exported, whole].map((each) => each.dispose()));
});

test("a checkpoint keeps the averages, and the optimizer's settings say that it averages", async () => {
    const whole = await gw.model.create(network(averaging()));
    await whole.fit(dataset(), { "epochs": 4 });
    const stopped = await gw.model.create(network(averaging()));
    await stopped.fit(dataset(), { "epochs": 2 });
    const bytes = await exportBytes(stopped, { "optimizer": true });
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));
    assert.deepEqual(header.optimizer.ema, { "decay": DECAY });
    assert.ok(header.variables.some(({ name, role }) => name === "optimizer/out/kernel/average" && role === "optimizer"));
    const resumed = await gw.model.import(bytes);
    assertSameWeights(await weightsOf(resumed, "average"), await weightsOf(stopped, "average"), "loaded");
    await resumed.fit(dataset(), { "epochs": 2 });
    assertSameWeights(await weightsOf(resumed, "average"), await weightsOf(whole, "average"), "resumed");
    await Promise.all([whole, stopped, resumed].map((each) => each.dispose()));
});

test("the training step with averages agrees with the interpreter bit for bit, in narrow floats too", () => {
    for (const precision of [undefined, "float16", "float64"]) {
        const description = network(averaging());
        if (precision) {
            description.inputs[0] = new L.Input({ "shape": [3], "dtype": precision });
            description.outputs[0] = new L.Dense({ "units": 2, "dtype": precision }).connect(description.inputs[0]);
        }
        const built = buildModel(description);
        const dtype = precision ?? "float32";
        const feeds = {
            [built.inputNames[0]]: [[0, 1, -1, 0.5, 1, 2], [2, 3], dtype],
            [built.targetNames[0]]: [[1, 0, -1, 0.5], [2, 2], built.graph.inputs.get(built.targetNames[0]).dtype],
            "optimizer:learningRate": [[0.05], [], "float64"]
        };
        compareWithInterpreter(built.graph, built.train, feeds, { "backend": CPU.name, device });
        assert.ok(built.averages[0].names.size > 0);
        built.release();
    }
});

test("each phase's optimizer keeps its own averages, and accumulated gradients average once per update", async () => {
    class Difference extends L.Layer {
        call([a, b], ops) {
            return ops.reduceMean(ops.square(ops.sub(a, b)), [1]);
        }
    }
    const x = new L.Input({ "shape": [3] });
    const wanted = new L.Input({ "shape": [2] });
    const a = new L.Dense({ "units": 2, "name": "a" }).connect(x);
    const b = new L.Dense({ "units": 2, "name": "b" }).connect(x);
    const phased = await gw.model.create({
        "inputs": [x, wanted], "outputs": [a, b],
        "phases": [
            { "name": "first", "objectives": [new Difference().connect(a, wanted)], "trains": (name) => name.startsWith("a/"), "optimizer": averaging() },
            { "name": "second", "objectives": [new Difference().connect(b, wanted)], "trains": (name) => name.startsWith("b/"), "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }) }
        ]
    });
    const pairs = new gw.data.Dataset(async (index) => ({ "x": [new gw.data.Tensor([index, 1, -index], [3]), new gw.data.Tensor([1, -1], [2])] }), { "batch": 2 });
    pairs.add(0, 1, 2, 3);
    await phased.fit(pairs, { "epochs": 2 });
    const [weights, averages] = [await weightsOf(phased), await weightsOf(phased, "average")];
    assert.notDeepEqual(averages["a/kernel"], weights["a/kernel"], "the first phase averages");
    assertSameValues(averages["b/kernel"], weights["b/kernel"], "the second keeps none: its weights");
    await phased.dispose();

    // Two batches an update: after two batches the average is the weight (its first update), and
    // after four it has moved once.
    const model = await gw.model.create(network(averaging({ "accumulationSteps": 2 })));
    await model.fit(dataset(2), { "epochs": 1 });
    const first = await weightsOf(model);
    assertSameWeights(await weightsOf(model, "average"), first, "after one update");
    await model.fit(dataset(2, 2), { "epochs": 1 });
    const second = await weightsOf(model);
    const moved = second["out/bias"].map((value, index) => Math.fround(Math.fround(first["out/bias"][index] * Math.fround(DECAY)) + Math.fround(value * Math.fround(1 - DECAY))));
    assertSameValues((await weightsOf(model, "average"))["out/bias"], moved, "after two updates");
    await model.dispose();
});

test("what does not fit the averages is refused by name", async () => {
    assert.throws(() => new gw.optimizers.SGD({ "ema": 0.9 }), /"ema" must be \{ decay \}/);
    assert.throws(() => new gw.optimizers.SGD({ "ema": { "decay": 1 } }), /"ema\.decay" must be a number from 0 up to, not including, 1/);
    assert.throws(() => new gw.optimizers.SGD({ "ema": { "decay": 0.9, "every": 2 } }), /"ema" must be \{ decay \}/);

    const plain = await gw.model.create(network(new gw.optimizers.SGD()));
    await assert.rejects(predicted(plain, { "weights": "average" }), /predict\(\): this model keeps no averages of its weights\. Give its optimizer "ema"/);
    await assert.rejects(plain.evaluate(dataset(), { "weights": "average" }), /evaluate\(\): this model keeps no averages/);
    await assert.rejects(plain.getWeights({ "weights": "average" }), /getWeights\(\): this model keeps no averages/);
    await assert.rejects(exportBytes(plain, { "average": true }), /export\(\): this model keeps no averages/);
    await assert.rejects(predicted(plain, { "weights": "mean" }), /"weights" must be "declared", "master" or "average"/);
    await plain.dispose();

    const model = await gw.model.create(network(averaging()));
    await assert.rejects(exportBytes(model, { "average": true, "optimizer": true }), /"average" must be true or false, and not true in a checkpoint/);
    await model.dispose();

    const resources = await Promise.all([0, 1].map(() => gw.backend.addResource({ "backend": "js" })));
    const shared = await gw.model.create({ ...network(averaging()), resources });
    await assert.rejects(predicted(shared, { "weights": "average" }), /the averages of the weights are read on one resource for now/);
    await shared.dispose();
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});
