// The weights of a phase's objectives, changed while the model lives (Model.setObjectiveWeights(),
// src/model/objective-weights.js): every training step is fed them, so the steps are not built
// again. A phase whose weight changes trains on as a model whose loss weight was replaced by
// import() does, bit for bit; a weight of 0 trains nothing and still reports the objective; a
// checkpoint keeps the weights it had; on several resources; from a callback of fit().

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";
import { adam, adversaries, assertSameWeights, assertWeightsClose, oneNetwork, resourcesOf, samples, sgd, twoNetworks, weightsOf } from "./phase-models.js";

const ids = await resourcesOf(2);
const headerOf = (bytes) => JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));
const lossesOf = (logs) => logs.map((epoch) => epoch.losses.train);

// Two networks as phases, the objectives weighing `weights`.
function weighted(weights, more = {}) {
    const options = twoNetworks([sgd(), adam()], more);
    options.phases.forEach((phase, index) => {
        phase.objectiveWeights = [weights[index]];
    });
    return options;
}

test("a phase whose objective's weight changes trains on as a model whose loss weight import() replaced, bit for bit", async () => {
    const phased = await gw.model.create(weighted([0.5, 3]));
    const nodes = phased[INTERNALS]().built.graph.nodes.length;
    const logs = await phased.fit(samples(), { "epochs": 2 });
    await phased.setObjectiveWeights({ "first": [2], "second": [0.25] });
    logs.push(...await phased.fit(samples(), { "epochs": 2 }));
    assert.equal(phased[INTERNALS]().built.graph.nodes.length, nodes, "nothing is built again");

    // Each network as a model of its own: its loss weight replaced in a checkpoint.
    const alone = async (name, optimizer, [before, after]) => {
        const first = await gw.model.create(oneNetwork(name, optimizer, { "lossWeights": [before] }));
        const epochs = await first.fit(samples({ "phased": false }), { "epochs": 2 });
        const second = await gw.model.import(await exportBytes(first, { "optimizer": true }), { "lossWeights": [after] });
        epochs.push(...await second.fit(samples({ "phased": false }), { "epochs": 2 }));
        const weights = await weightsOf(second);
        await Promise.all([first, second].map((model) => model.dispose()));
        return { weights, "losses": lossesOf(epochs) };
    };
    const a = await alone("a", sgd(), [0.5, 2]);
    const b = await alone("b", adam(), [3, 0.25]);
    assertSameWeights(await weightsOf(phased, "a"), a.weights, "the first phase");
    assertSameWeights(await weightsOf(phased, "b/"), b.weights, "the second phase");
    assert.deepEqual(lossesOf(logs), a.losses.map((losses, epoch) => [losses[0], b.losses[epoch][0]]));

    // Set before any training, they are the weights the model would have been created with.
    const set = await gw.model.create(weighted([1, 1]));
    await set.setObjectiveWeights({ "second": [0.25], "first": [2] });
    const created = await gw.model.create(weighted([2, 0.25]));
    assert.deepEqual(await set.fit(samples(), { "epochs": 2 }), await created.fit(samples(), { "epochs": 2 }));
    assertSameWeights(await weightsOf(set), await weightsOf(created), "set before training");
    await Promise.all([phased, set, created].map((model) => model.dispose()));
});

test("a weight of 0 trains nothing of its objective, whose value is still reported; one phase's weights leave the other's", async () => {
    const model = await gw.model.create(weighted([1, 1]));
    await model.setObjectiveWeights({ "second": [0] });
    const before = await weightsOf(model, "b/");
    const logs = await model.fit(samples(), { "epochs": 2 });
    assertSameWeights(await weightsOf(model, "b/"), before, "a weight of 0");
    assert.ok(logs.every((epoch) => epoch.losses.train[1] > 0), "its objective is still computed");
    assert.equal(logs[0].losses.train[1], logs[1].losses.train[1]);
    const other = await gw.model.create(weighted([1, 1]));
    await other.fit(samples(), { "epochs": 2 });
    assertSameWeights(await weightsOf(model, "a"), await weightsOf(other, "a"), "the other phase");
    // Early stopping's "loss" is the weighted sum, with the weights as they are.
    const watched = await model.fit(samples(), { "epochs": 1, "validationData": samples(), "earlyStopping": { "patience": 1 } });
    assert.equal(watched.length, 1);
    await Promise.all([model, other].map((each) => each.dispose()));
});

test("a saved model holds the weights it had, and a checkpoint resumes with them, bit for bit", async () => {
    const whole = await gw.model.create(adversaries());
    await whole.fit(samples(), { "epochs": 1 });
    await whole.setObjectiveWeights({ "generator": [0.3] });
    await whole.fit(samples(), { "epochs": 3 });

    const stopped = await gw.model.create(adversaries());
    await stopped.fit(samples(), { "epochs": 1 });
    await stopped.setObjectiveWeights({ "generator": [0.3] });
    await stopped.fit(samples(), { "epochs": 1 });
    const bytes = await exportBytes(stopped, { "optimizer": true });
    const header = headerOf(bytes);
    assert.deepEqual([header.format, header.model.lossWeights], [3, [1, 0.3]]);
    const resumed = await gw.model.import(bytes);
    await resumed.fit(samples(), { "epochs": 2 });
    assertSameWeights(await weightsOf(resumed), await weightsOf(whole), "resumed");
    // A model file without the optimizers' state holds them too, and so does a copy with a precision plan.
    assert.deepEqual(headerOf(await exportBytes(resumed)).model.lossWeights, [1, 0.3]);
    const planned = await gw.precision.apply(resumed, { "weights": { "critic/kernel": "float16" } });
    assert.deepEqual(headerOf(await exportBytes(planned)).model.lossWeights, [1, 0.3]);
    await Promise.all([whole, stopped, resumed, planned].map((model) => model.dispose()));
});

test("on several resources every way, and from a callback of fit(), as on one resource between two calls", async () => {
    const trained = async (more = {}) => {
        const model = await gw.model.create(adversaries(() => more));
        const logs = await model.fit(samples(), { "epochs": 2 });
        await model.setObjectiveWeights({ "generator": [0.3], "critic": [2] });
        logs.push(...await model.fit(samples(), { "epochs": 2 }));
        const result = { "weights": await weightsOf(model), "losses": lossesOf(logs) };
        await model.dispose();
        return result;
    };
    const one = await trained();
    const unchanged = await gw.model.create(adversaries());
    await unchanged.fit(samples(), { "epochs": 4 });
    assert.notDeepEqual(await weightsOf(unchanged), one.weights);

    const layers = { "generatorHidden": ids[0], "generator": ids[1], "critic": ids[1] };
    const remote = await machine();
    try {
        assert.deepEqual(await trained({ "resources": [remote.id] }), one, "another instance");
        assert.deepEqual(await trained({ "resources": ids, "distribution": { "mode": "sections", layers } }), one, "sections");
        for (const [label, more] of [
            ["divided", { "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 1 } }],
            ["beside another instance", { "resources": [ids[0], remote.id], "distribution": { "mode": "replicas", "shares": [1, 1] } }],
            ["sections in parts", { "resources": ids, "distribution": { "mode": "sections", layers, "microbatches": 2 } }]
        ]) {
            assertWeightsClose((await trained(more)).weights, one.weights, 1e-5, label);
        }
        const rounds = await trained({ "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 2 } });
        assert.ok(Object.values(rounds.weights).flat().every(Number.isFinite));
    } finally {
        await remote.remove();
    }

    // From a callback, the weights hold from the next step on.
    const called = await gw.model.create(adversaries());
    const logs = await called.fit(samples(), {
        "epochs": 4,
        "callbacks": { "onEpochEnd": async (epoch) => {
            if (epoch === 1) {
                await called.setObjectiveWeights({ "generator": [0.3], "critic": [2] });
            }
        } }
    });
    assertSameWeights(await weightsOf(called), one.weights, "from a callback");
    assert.deepEqual(lossesOf(logs), one.losses);
    await Promise.all([unchanged, called].map((model) => model.dispose()));
});

test("what does not fit is refused by name, and then nothing changes", async () => {
    const model = await gw.model.create(adversaries());
    await assert.rejects(model.setObjectiveWeights({ "generator": [0.5], "judge": [1] }), /setObjectiveWeights\(\): the model has no phase "judge"\. Its phases: "critic", "generator"\./);
    await assert.rejects(model.setObjectiveWeights({ "generator": [0.5], "critic": [1, 2] }), /setObjectiveWeights\(\): phase "critic" needs one number per objective \(1\)\./);
    await assert.rejects(model.setObjectiveWeights({ "generator": [NaN] }), /phase "generator" needs one number per objective \(1\)/);
    await assert.rejects(model.setObjectiveWeights([1, 1]), /setObjectiveWeights\(\) takes an object: the name of a phase, and one number per objective of that phase\./);
    assert.deepEqual(headerOf(await exportBytes(model)).model.lossWeights, [1, 1]);
    const plain = await gw.model.create(oneNetwork("a", sgd()));
    await assert.rejects(plain.setObjectiveWeights({ "a": [1] }), /setObjectiveWeights\(\): this model has no phases\./);
    await Promise.all([model, plain].map((each) => each.dispose()));
    await assert.rejects(model.setObjectiveWeights({ "generator": [1] }), /disposed/);
});
