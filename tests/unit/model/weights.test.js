// Model.getWeights() and Model.setWeights() (src/model/weights.js): weights read and set back
// change no result, on one resource, on several, in sections and on another instance, for weights
// with masters and scaled weights too; what each gives and refuses; and calls from fit()'s callbacks.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose, assertSameValues, CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";
import { freeAll, numbersOf, predictionsOf, weightsDataset, weightsModel, weightsSetBack } from "../../helpers/weight-models.js";

const NAMES = [
    "hidden/kernel", "hidden/bias", "normal/gamma", "normal/beta", "normal/movingMean", "normal/movingVariance",
    "middle/kernel", "middle/bias", "scores/kernel", "scores/bias"
];

async function assertSetBack(options) {
    const tensors = gw.memory().tensors;
    const { equal, moved } = await weightsSetBack(options);
    equal.forEach(([what, before, after]) => assertSameValues(after, before, what));
    moved.forEach(([what, before, between]) => assert.notDeepEqual(between, before, `${what}: training moves it`));
    assert.equal(gw.memory().tensors, tensors, "no tensor is left");
}

test("weights read and set back change no result", async () => {
    await assertSetBack({ "plan": false });
    await assertSetBack({ "plan": true });
});

test("weights read and set back change no result on several resources, in sections and on another instance", async () => {
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const remote = await machine();
    try {
        for (const plan of [false, true]) {
            await assertSetBack({ plan, "resources": ids });
            await assertSetBack({ plan, "resources": ids, "distribution": { "mode": "replicas", "shares": [1, 2] } });
            await assertSetBack({ plan, "resources": ids, "distribution": { "mode": "sections", "layers": { "hidden": ids[0], "normal": ids[0], "middle": ids[1], "scores": ids[1] } } });
            await assertSetBack({ plan, "resources": [remote.id] });
            await assertSetBack({ plan, "resources": [ids[0], remote.id] });
        }
    } finally {
        await remote.remove();
        await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
    }
});

test("getWeights() gives what a model file holds, declared or as masters", async () => {
    const model = await weightsModel();
    await model.fit(weightsDataset(), { "epochs": 1 });
    const declared = await model.getWeights();
    const masters = await model.getWeights({ "weights": "master" });
    assert.deepEqual(Object.keys(declared).sort(), [...NAMES].sort(), "no optimizer state, no metrics");
    assert.deepEqual(Object.keys(masters), Object.keys(declared));
    assert.deepEqual([declared["middle/kernel"].dtype, masters["middle/kernel"].dtype], ["fp8_e4m3", "float32"]);
    assert.deepEqual([declared["hidden/kernel"].dtype, masters["hidden/kernel"].dtype], ["float32", "float32"], "a scaled weight's values, not its codes");
    assert.deepEqual([...declared["hidden/kernel"].shape], [8, 6]);

    // A model file holds the same: a float model that takes its weights gets these values.
    const plain = await weightsModel({ "plan": false });
    await plain.importWeights(await exportBytes(model));
    const loaded = await plain.getWeights();
    const [expected, found, kept] = [await numbersOf(declared), await numbersOf(loaded), await numbersOf(masters)];
    NAMES.forEach((name) => assertSameValues(found[name], expected[name], name));
    assert.notDeepEqual(kept["hidden/kernel"], expected["hidden/kernel"]);
    assert.notDeepEqual(kept["middle/kernel"], expected["middle/kernel"]);
    // So a float model with the declared weights predicts what the narrow one does.
    assertClose(await predictionsOf(plain), await predictionsOf(model), 1e-6);

    const some = await model.getWeights({ "names": ["scores/bias", "normal/movingMean", "scores/bias"] });
    assert.deepEqual(Object.keys(some).sort(), ["normal/movingMean", "scores/bias"]);
    assert.deepEqual(await model.getWeights({ "names": [] }), {});
    [declared, masters, loaded, some].forEach(freeAll);
    await plain.dispose();
    await model.dispose();
});

test("declared weights set back predict the same: exactly for a narrow float, to rounding for a scaled weight", async () => {
    const model = await weightsModel();
    await model.fit(weightsDataset(), { "epochs": 2 });
    const before = await predictionsOf(model);
    const weights = await model.getWeights();
    const { "hidden/kernel": scaled, ...others } = weights;
    await model.setWeights(others);
    assertSameValues(await predictionsOf(model), before, "without the scaled weight");
    await model.setWeights({ "hidden/kernel": scaled });
    assertClose(await predictionsOf(model), before, 1e-6);
    freeAll(weights);
    await model.dispose();
});

test("the tensors are copies: those given and those read change nothing, and training does not change them", async () => {
    const model = await weightsModel({ "plan": false });
    const bias = new Float32Array([3, 4]);
    const given = new gw.data.Tensor(bias, [2]);
    await model.setWeights({ "scores/bias": given });
    bias.fill(9);
    const read = await model.getWeights({ "names": ["scores/bias"] });
    assert.deepEqual(await numbersOf(read), { "scores/bias": [3, 4] });
    await model.fit(weightsDataset(), { "epochs": 1 });
    assert.deepEqual(await numbersOf(read), { "scores/bias": [3, 4] });
    assert.equal(given.disposed, false);
    // Any dtype is converted to the one the weight is kept in.
    const whole = new gw.data.Tensor([1, -2], [2], { "dtype": "int32" });
    await model.setWeights({ "scores/bias": whole });
    const after = await model.getWeights({ "names": ["scores/bias"] });
    assert.equal(after["scores/bias"].dtype, "float32");
    assert.deepEqual(await numbersOf(after), { "scores/bias": [1, -2] });
    [given, whole].forEach((tensor) => tensor.dispose());
    [read, after].forEach(freeAll);
    await model.dispose();
});

test("weights are read and set from fit()'s callbacks, on one resource and on two", async () => {
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    for (const resources of [ids.slice(0, 1), ids]) {
        const model = await weightsModel({ resources });
        let first;
        let expected;
        await model.fit(weightsDataset(), { "epochs": 3, "callbacks": { "onEpochEnd": async (epoch) => {
            if (first === undefined) {
                first = await model.getWeights({ "weights": "master" });
                expected = await predictionsOf(model);
            } else {
                assert.notDeepEqual(await predictionsOf(model), expected, `epoch ${epoch} trains`);
                await model.setWeights(first);
            }
            assertSameValues(await predictionsOf(model), expected, `after epoch ${epoch}`);
        } } });
        assertSameValues(await predictionsOf(model), expected, "after fit()");
        freeAll(first);
        await model.dispose();
    }
    await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
});

test("a loaded model's weights, a quantized file's codes and scales among them, go back exactly", async () => {
    const model = await weightsModel({ "plan": false });
    const loaded = await gw.model.import(await exportBytes(model, { "quantize": "int4" }));
    const before = await predictionsOf(loaded);
    const weights = await loaded.getWeights();
    assert.equal(weights["hidden/kernel/codes"].dtype, "int4");
    assert.deepEqual([...weights["hidden/kernel/scale"].shape], [6]);
    const zeros = new gw.data.Tensor(new Float32Array(6), [6]);
    await loaded.setWeights({ "hidden/kernel/scale": zeros });
    assert.notDeepEqual(await predictionsOf(loaded), before);
    await loaded.setWeights(weights, { "strict": true });
    assertSameValues(await predictionsOf(loaded), before, "set back");
    zeros.dispose();
    freeAll(weights);
    await loaded.dispose();
    await model.dispose();
});

test("what does not fit is refused, and nothing is set", async () => {
    const model = await weightsModel();
    const before = await predictionsOf(model);
    const bias = new gw.data.Tensor([5, 6], [2]);
    const wrong = new gw.data.Tensor([5, 6, 7], [3]);
    const gone = new gw.data.Tensor([5, 6], [2]);
    gone.dispose();
    await assert.rejects(model.getWeights({ "names": ["scores/bias", "head/bias"] }), /getWeights\(\): this model has no weight "head\/bias"\. Its weights: .*hidden\/kernel/);
    await assert.rejects(model.getWeights({ "names": "scores/bias" }), /"names" must be an array of weight names/);
    await assert.rejects(model.getWeights({ "weights": "codes" }), /getWeights\(\): "weights" must be "declared", "master" or "average"/);
    await assert.rejects(model.getWeights({ "name": [] }), /there is no option "name"\. The options: names, weights/);
    await assert.rejects(model.setWeights(), /setWeights\(\) needs an object of tensors/);
    await assert.rejects(model.setWeights([bias]), /setWeights\(\) needs an object of tensors/);
    await assert.rejects(model.setWeights({ "scores/bias": bias, "head/bias": bias }), /setWeights\(\): this model has no weight "head\/bias"/);
    await assert.rejects(model.setWeights({ "scores/bias": bias, "middle/bias": [1, 2, 3, 4, 5] }), /the value of "middle\/bias" must be a gw\.data\.Tensor/);
    await assert.rejects(model.setWeights({ "scores/bias": bias, "middle/bias": wrong }), /variable "middle\/bias" has shape \[3\] as given, but \[5\] in this model/);
    await assert.rejects(model.setWeights({ "scores/bias": gone }), /the tensor of "scores\/bias" has been disposed/);
    await assert.rejects(model.setWeights({ "scores/bias": bias }, { "strict": true }), /every weight must be given\. Missing: .*scores\/kernel/);
    await assert.rejects(model.setWeights({}, { "strict": 1 }), /setWeights\(\): "strict" must be true or false/);
    assertSameValues(await predictionsOf(model), before, "nothing was set");
    await model.dispose();
    await assert.rejects(model.getWeights(), /disposed/);
    await assert.rejects(model.setWeights({ "scores/bias": bias }), /disposed/);
    [bias, wrong].forEach((tensor) => tensor.dispose());
});
