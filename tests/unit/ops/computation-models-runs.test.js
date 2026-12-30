// The runs of a Computation that names models (src/ops/eager/computation.js, models.js), on the
// CPU: each run reads the weights as they are then, after fit(), setWeights() and importWeights(),
// its work on them kept until they are written; a run takes its turn in the model's call queue, after
// a fit() made before it and at once from a fit()'s callback; a model disposed takes the steps
// that run it along. And what ops.predict() and a Computation's `models` refuse.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { STEPS } from "../../../src/ops/eager/computation.js";
import { inputsOf, KINDS, numbers, trainedModel } from "../../helpers/computation-models.js";
import { CPU, assertSameValues } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";

const { Computation } = gw.ops;

// A dataset of 8 samples for the network "dense".
function denseData() {
    const dataset = new gw.data.Dataset(async (k) => ({ "x": new gw.data.Tensor(numbers(6, k), [6]), "y": new gw.data.Tensor(numbers(3, 50 + k), [3]) }), { "batch": 4 });
    dataset.add(...Array.from({ "length": 8 }, (_, k) => k));
    return dataset;
}

// ops.predict()'s values beside predict()'s now, bit for bit; resolves to them.
async function agreesNow(computation, model, x, label) {
    using computed = await computation.run([x]);
    using predicted = await model.predict(x);
    const values = await computed.data();
    assertSameValues(values, await predicted.data(), label);
    return values;
}

test("each run reads the weights as they are: after fit(), setWeights() and importWeights(), its work on them kept (bfloat16's casts) done again", async () => {
    const model = await trainedModel("dense", { "compile": { "precision": "bfloat16" } });
    using computation = new Computation({ "models": [model], "call": (ops, x) => ops.predict(model, x) });
    using x = inputsOf("dense", 3, 60)[0];
    try {
        const first = await agreesNow(computation, model, x, "first");
        const saved = await exportBytes(model);
        await model.fit(denseData(), { "epochs": 1 });
        const trained = await agreesNow(computation, model, x, "after fit()");
        assert.notDeepEqual(trained, first);
        const weights = await model.getWeights({ "weights": "master" });
        const doubled = Object.fromEntries(await Promise.all(Object.entries(weights).map(async ([name, tensor]) => [name, await gw.ops.eager.mul(tensor, 2)])));
        await model.setWeights(doubled);
        assert.notDeepEqual(await agreesNow(computation, model, x, "after setWeights()"), trained);
        await model.importWeights(saved);
        assertSameValues(await agreesNow(computation, model, x, "after importWeights()"), first, "the saved weights again");
        assert.equal(computation[STEPS].size, 1, "one step throughout");
        [...Object.values(weights), ...Object.values(doubled)].forEach((tensor) => tensor.dispose());
    } finally {
        await model.dispose();
    }
});

test("a run takes its turn after the calls made on the model before it, a fit() among them; from a callback of fit(), at once", async () => {
    const model = await trainedModel("dense");
    using computation = new Computation({ "models": [model], "call": (ops, x) => ops.predict(model, x) });
    using x = inputsOf("dense", 3, 61)[0];
    try {
        const inside = [];
        const training = model.fit(denseData(), {
            "epochs": 2,
            "callbacks": { "onEpochEnd": async () => inside.push(await agreesNow(computation, model, x, "in a callback")) }
        });
        // Made while fit() runs: it waits for it.
        using after = await computation.run([x]);
        await training;
        assert.equal(inside.length, 2);
        assert.notDeepEqual(inside[0], inside[1]);
        assertSameValues(await after.data(), inside[1], "after fit(), its last weights");
    } finally {
        await model.dispose();
    }
});

test("a model disposed takes the steps that run it along; a run after it, and a Computation naming it, are refused; a Computation disposed stops listening", async () => {
    const model = await trainedModel("dense");
    const computation = new Computation({ "models": [model], "call": (ops, x) => ops.predict(model, x) });
    using x = inputsOf("dense", 2, 62)[0];
    (await computation.run([x])).dispose();
    assert.equal(computation[STEPS].size, 1);
    await model.dispose();
    assert.equal(computation[STEPS].size, 0);
    await assert.rejects(computation.run([x]), /A model of this Computation was disposed/);
    assert.throws(() => new Computation({ "models": [model], "call": (ops, x) => x }), /cannot name a model that was disposed/);
    computation.dispose();
    const other = await trainedModel("dense");
    new Computation({ "models": [other], "call": (ops, x) => x }).dispose();
    await other.dispose();
});

test("what ops.predict() refuses: a model not named, inputs not the model's, options", async () => {
    const model = await trainedModel("two");
    const plain = await trainedModel("dense");
    const [first, second] = inputsOf("two", 2, 63);
    using odd = new gw.data.Tensor(numbers(6, 64), [3, 2]);
    using wide = new gw.data.Tensor(numbers(8, 65), [2, 4]);
    using whole = new gw.data.Tensor([1, 2, 3, 4, 5, 6], [2, 3], { "dtype": "int32" });
    const refuses = async (models, call, inputs, pattern) => {
        using computation = new Computation({ models, call });
        await assert.rejects(computation.run(inputs), pattern);
    };
    try {
        await refuses(undefined, (ops, a) => ops.predict(model, a), [first], /names in its option "models"/);
        await refuses([plain], (ops, a) => ops.predict(model, a), [first], /not one of the Computation's "models"/);
        await refuses([model], (ops, a) => ops.predict(model, [a]), [first], /has 2 input\(s\), but got an array of 1/);
        await refuses([model], (ops, a) => ops.predict(model, a), [first], /depend on the inputs "input_\d+", "input_\d+"/);
        await refuses([model], (ops, a) => ops.predict(model, [a, null]), [first], /is null, but the outputs depend on it/);
        await refuses([model], (ops, a, b) => ops.predict(model, [b, a]), [first, second], /takes values of shape \[batch, 3\], but got \[2, 2\]/);
        await refuses([model], (ops, a, b) => ops.predict(model, [a, b]), [whole, second], /takes "float32", but got "int32"/);
        await refuses([model], (ops, a, b) => ops.predict(model, [a, b]), [first, odd], /batches of 2 and 3/);
        await refuses([model], (ops) => ops.predict(model, [1, 2]), [], /is a number, but it must be a value of this call/);
        await refuses([model], (ops, a, b) => ops.predict(model, [a, b], { "weight": "master" }), [first, second], /there is no option "weight"/);
        await refuses([model], (ops, a, b) => ops.predict(model, [a, b], { "weights": "best" }), [first, second], /"weights" must be "declared", "master" or "average"/);
        await refuses([model], (ops, a, b) => ops.predict(model, [a, b], { "weights": "average" }), [first, second], /keeps no averages of its weights/);
        await refuses([plain], (ops, a) => ops.predict(plain, a), [wide], /takes values of shape \[batch, 6\], but got \[2, 4\]/);
    } finally {
        [first, second].forEach((tensor) => tensor.dispose());
        await Promise.all([model.dispose(), plain.dispose()]);
    }
});

test("what a Computation's models refuse: not an array, not a model, twice; on two resources, in sections, on another instance, another resource named", async () => {
    const model = await trainedModel("dense");
    const call = (ops, x) => ops.predict(model, x);
    assert.throws(() => new Computation({ "models": model, call }), /must be an array of models/);
    assert.throws(() => new Computation({ "models": [model, {}], call }), /models\[1\] is not a model/);
    assert.throws(() => new Computation({ "models": [model, model], call }), /names a model twice/);
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const remote = await machine();
    const network = KINDS.dense("float32");
    const sections = await gw.model.create({
        "resources": ids, "distribution": { "mode": "sections", "layers": { [network.outputs[0].name]: ids[1] } },
        "inputs": network.inputs, "outputs": network.outputs, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD()
    });
    const elsewhere = await trainedModel("dense", { "resources": [ids[0]] });
    const onRemote = await trainedModel("dense", { "resources": [remote.id] });
    using x = inputsOf("dense", 2, 66)[0];
    const refuses = async (options, pattern) => {
        using computation = new Computation(options);
        await assert.rejects(computation.run([x]), pattern);
    };
    try {
        await refuses({ "models": [model, elsewhere], call }, /models\[0\]'s are on resource ".+" and models\[1\]'s on ".+"/);
        await refuses({ "models": [sections], "call": (ops, x) => ops.predict(sections, x) }, /in sections/);
        await refuses({ "models": [onRemote], "call": (ops, x) => ops.predict(onRemote, x) }, /another instance's \("remote"\)/);
        await refuses({ "models": [model], "resource": ids[0], call }, /runs on resource ".+", but its models' weights are on resource/);
    } finally {
        await Promise.all([model.dispose(), sections.dispose(), elsewhere.dispose(), onRemote.dispose()]);
        await remote.remove();
        for (const id of ids) {
            await gw.backend.removeResource(id);
        }
    }
});

test("ops.predict() is a Computation's alone: refused in a layer, as an eager op, and as the name of an op of one's own", async () => {
    class Predicting extends gw.layers.Layer {
        call([x], ops) {
            return ops.predict(null, x);
        }
    }
    const input = new gw.layers.Input({ "shape": [2] });
    await assert.rejects(gw.model.create({ "inputs": [input], "outputs": [new Predicting().connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() }), /ops.predict\(\) runs a model in a Computation's call\(\)/);
    using x = new gw.data.Tensor([1, 2], [1, 2]);
    await assert.rejects(gw.ops.eager.predict(x), /gw.ops.eager.predict\(\) is not an eager op: a model predicts with model.predict\(\)/);
    assert.throws(() => gw.ops.define({ "name": "predict", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "reference": () => {} }), /"predict" cannot name an op/);
});
