// A model with phases (src/model/build/phases.js) on several resources: its batches divided among
// replicas (src/model/parallel.js: each phase's gradient step on the shares, its update on the
// primary, in turn), on another instance's resource, balanced, in rounds and in sections. What a
// model without phases promises there holds: two phases that share nothing train as two models
// on the same resources, bit for bit; against one resource the results differ by the order of
// additions; "js" and "wasm" compute alike; sections and another instance give the whole's bits.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertSameValues, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";
import { adam, adversaries, assertSameWeights, assertWeightsClose, oneNetwork, resourcesOf, samples, sgd, twoNetworks, wantedOf, weightFeeds, weightsOf, xOf } from "./phase-models.js";

const ids = await resourcesOf(2);
const [wasm] = await resourcesOf(1, "wasm");
const device = await CPU.module.createDevice({ "resource": "test-device" });

// A generator and a critic trained for three epochs with `more` options: { weights, logs, evaluated }.
async function trained(more = {}, data = samples()) {
    const model = await gw.model.create(adversaries(() => more));
    const logs = await model.fit(data, { "epochs": 3 });
    const result = { "weights": await weightsOf(model), "losses": logs.map((epoch) => epoch.losses.train), "evaluated": (await model.evaluate(data)).losses, "mode": model.distribution().mode };
    await model.dispose();
    return result;
}

const one = await trained();

test("on two resources, two phases that share nothing train as two models on those resources do, bit for bit", async () => {
    const phased = await gw.model.create(twoNetworks([sgd(), adam()], { "resources": ids }));
    const logs = await phased.fit(samples(), { "epochs": 3 });
    const alone = async (name, optimizer) => {
        const model = await gw.model.create(oneNetwork(name, optimizer, { "resources": ids }));
        return { model, "logs": await model.fit(samples({ "phased": false }), { "epochs": 3 }) };
    };
    const first = await alone("a", sgd());
    const second = await alone("b", adam());
    assertSameWeights(await weightsOf(phased, "a"), await weightsOf(first.model), "the first phase's network");
    assertSameWeights(await weightsOf(phased, "b/"), await weightsOf(second.model), "the second phase's network");
    logs.forEach((epoch, index) => assertSameValues(epoch.losses.train, [first.logs[index].losses.train[0], second.logs[index].losses.train[0]], `epoch ${index}`));
    const evaluated = await phased.evaluate(samples());
    assertSameValues(evaluated.losses, [(await first.model.evaluate(samples({ "phased": false }))).losses[0], (await second.model.evaluate(samples({ "phased": false }))).losses[0]], "evaluate()");
    assert.deepEqual(phased.distribution().resources.map(({ resource, share }) => [resource, share]), ids.map((id) => [id, 0.5]));
    // A fixed bug: the plan was the evaluation's, which has no loss to differentiate.
    for (const id of ids) {
        assert.ok(phased.plan(id).nodes.some((node) => node.layer.startsWith("loss:")), "the plan of the first phase's gradient step");
    }
    await Promise.all([phased, first.model, second.model].map((model) => model.dispose()));
});

test("a generator and a critic on two resources train as on one, but for the order of additions; \"js\" and \"wasm\" alike", async () => {
    const two = await trained({ "resources": ids });
    assert.equal(two.mode, "replicas");
    assertWeightsClose(two.weights, one.weights, 1e-6, "two resources");
    two.evaluated.forEach((loss, index) => assert.ok(Math.abs(loss - one.evaluated[index]) <= 1e-6 * Math.abs(one.evaluated[index]), `evaluate() ${index}`));
    assert.deepEqual(await trained({ "resources": [ids[0], wasm] }), two);
    assert.deepEqual(await trained({ "resources": [wasm, ids[1]] }), two);
    // Three samples to one resource, one to the other; and a batch smaller than the resources.
    assertWeightsClose((await trained({ "resources": ids, "distribution": { "mode": "replicas", "shares": [3, 1] } })).weights, one.weights, 1e-6, "given shares");
    const single = await trained({}, samples({ "count": 3, "batch": 1 }));
    assertWeightsClose((await trained({ "resources": ids }, samples({ "count": 3, "batch": 1 }))).weights, single.weights, 1e-6, "batches of one sample");
});

test("each phase's gradient step agrees with the interpreter bit for bit, and the update steps keep each optimizer's state", () => {
    const built = buildModel(adversaries(), { "parallel": true });
    const feeds = { [built.inputNames[0]]: [[0, 1, 2, 3].flatMap(xOf), [4, 3]], [built.inputNames[1]]: [[0, 1, 2, 3].flatMap(wantedOf), [4, 2]], ...weightFeeds(built) };
    for (const phase of built.phases) {
        assert.equal(phase.train, null);
        compareWithInterpreter(built.graph, phase.split.gradients, feeds, { "backend": CPU.name, device });
        assert.ok(phase.split.update.assigns.length > 0 && phase.split.trained.every(({ variable }) => variable.startsWith(phase.name)), phase.name);
    }
    assert.deepEqual(built.phases[1].split.trained.map(({ input }) => input), ["gradient:generatorHidden/kernel", "gradient:generatorHidden/bias", "gradient:generator/kernel", "gradient:generator/bias"]);
    assert.ok([...built.graph.variables.keys()].some((name) => name.startsWith("optimizer/phase:critic/")));
    assert.ok(!built.replicated.some((name) => name.startsWith("optimizer/")), "the others hold no optimizer state");
    built.release();
});

test("on a resource of another instance, alone and beside a local one, as on local ones bit for bit", async () => {
    const remote = await machine();
    try {
        const there = await trained({ "resources": [remote.id] });
        assertSameWeights(there.weights, one.weights, "another instance's resource");
        assert.deepEqual(there.losses, one.losses);
        assert.ok(remote.steps["train:0"] > 0 && remote.steps["train:1"] > 0, JSON.stringify(remote.steps));
        const two = await trained({ "resources": ids });
        assert.deepEqual(await trained({ "resources": [ids[0], remote.id] }), two);
        assert.deepEqual(await trained({ "resources": [remote.id, ids[0]] }), two);
    } finally {
        await remote.remove();
    }
});

test("in sections a model with phases trains as the whole, bit for bit; in parts of a batch but for the order of additions", async () => {
    const placed = { "mode": "sections", "layers": { "generatorHidden": ids[0], "generator": ids[1], "critic": ids[1] } };
    const cut = await trained({ "resources": ids, "distribution": placed });
    assert.equal(cut.mode, "sections");
    assert.deepEqual({ ...cut, "mode": "single" }, one);
    assert.deepEqual({ ...await trained({ "resources": ids, "distribution": "sections" }), "mode": "single" }, one);
    // In parts (sections/microbatches.js): each phase's split step on the parts, in turn; two
    // phases that share nothing as two models in parts, bit for bit.
    for (const microbatches of [2, 3]) {
        const parts = await trained({ "resources": ids, "distribution": { ...placed, microbatches } });
        assertWeightsClose(parts.weights, one.weights, 1e-5, `${microbatches} parts`);
        parts.losses.flat().forEach((loss, index) => assert.ok(Math.abs(loss - one.losses.flat()[index]) < 1e-5, `${microbatches} parts: loss ${index}`));
        parts.evaluated.forEach((loss, index) => assert.ok(Math.abs(loss - one.evaluated[index]) < 1e-5, `${microbatches} parts: evaluated ${index}`));
    }
    const inParts = (layers) => ({ "resources": ids, "distribution": { "mode": "sections", layers, "microbatches": 2 } });
    const phased = await gw.model.create(twoNetworks(undefined, inParts({ "aHidden": ids[0], "a": ids[1], "b": ids[1] })));
    const first = await gw.model.create(oneNetwork("a", sgd(), inParts({ "aHidden": ids[0], "a": ids[1] })));
    const second = await gw.model.create(oneNetwork("b", adam(), inParts({ "b": ids[1] })));
    const logs = await phased.fit(samples(), { "epochs": 3 });
    const alone = [await first.fit(samples({ "phased": false }), { "epochs": 3 }), await second.fit(samples({ "phased": false }), { "epochs": 3 })];
    assert.deepEqual(phased.distribution().resources.map((resource) => resource.microbatches), [2, 2]);
    assertSameWeights(await weightsOf(phased, "a"), await weightsOf(first), "the first phase in parts");
    assertSameWeights(await weightsOf(phased, "b/"), await weightsOf(second), "the second phase in parts");
    assert.deepEqual(logs.map((epoch) => epoch.losses.train), alone[0].map((epoch, index) => [epoch.losses.train[0], alone[1][index].losses.train[0]]));
    await Promise.all([phased, first, second].map((model) => model.dispose()));
    // "auto" decides for a model with phases as for any (here: one resource is fastest).
    const chosen = await trained({ "resources": ids, "distribution": "auto" });
    assertWeightsClose(chosen.weights, one.weights, 1e-6, "auto");
});

test("in rounds every resource trains both phases on whole batches, and all hold the same weights after a pass", async () => {
    const model = await gw.model.create(adversaries(() => ({ "resources": ids, "distribution": "replicas" })));
    const data = samples({ "count": 32 });
    const logs = await model.fit(data, { "epochs": 4 });
    assert.equal(model.distribution().resources.every(({ syncEvery }) => syncEvery >= 1), true);
    assert.ok(logs.every((epoch) => epoch.losses.train.every(Number.isFinite)));
    // Evaluated on both resources as a model on one resource evaluates with the primary's weights.
    const single = await gw.model.create(adversaries());
    const weights = await model.getWeights({ "weights": "master" });
    await single.setWeights(weights);
    Object.values(weights).forEach((tensor) => tensor.dispose());
    assertSameValues((await model.evaluate(data)).losses, (await single.evaluate(data)).losses, "every resource holds the averaged weights");
    await assert.rejects(gw.model.create(twoNetworks([sgd({ "accumulationSteps": 2 }), adam({ "accumulationSteps": 2 })], { "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 2 } })), /trained in rounds .* cannot accumulate gradients/);
    await Promise.all([model, single].map((each) => each.dispose()));
});

test("a checkpoint of a model with phases on two resources resumes bit for bit, and a file loads onto several", async () => {
    const whole = await gw.model.create(twoNetworks([sgd(), adam()], { "resources": ids }));
    await whole.fit(samples(), { "epochs": 4 });
    const stopped = await gw.model.create(twoNetworks([sgd(), adam()], { "resources": ids }));
    await stopped.fit(samples(), { "epochs": 2 });
    const resumed = await gw.model.import(await exportBytes(stopped, { "optimizer": true }), { "resources": ids });
    await resumed.fit(samples(), { "epochs": 2 });
    assertSameWeights(await weightsOf(resumed), await weightsOf(whole), "resumed on two resources");
    // The same checkpoint on one resource goes on as a model on one does: close, not the same bits.
    const moved = await gw.model.import(await exportBytes(stopped, { "optimizer": true }));
    await moved.fit(samples(), { "epochs": 2 });
    assertWeightsClose(await weightsOf(moved), await weightsOf(whole), 1e-6, "resumed on one");
    await Promise.all([whole, stopped, resumed, moved].map((model) => model.dispose()));
});
