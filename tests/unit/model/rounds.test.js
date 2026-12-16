// Rounds (distribution { mode: "replicas", syncEvery }, step 8 of the distribution plan,
// src/model/distribution/rounds.js): each resource trains whole batches alone and the weights are
// averaged after every round, so that two machines train an epoch nearly twice as fast as one; the
// replicas hold the same weights after a pass; "auto" lengthens a round where the exchange costs.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset, exportBytes } from "../../helpers/models.js";

const L = gw.layers;

function model(resources, distribution, optimizer = new gw.optimizers.Adam({ "learningRate": 0.01 }), units = 16) {
    const input = new L.Input({ "shape": [8] });
    return gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "units": 1, "name": "out" }).connect(new L.Dense({ units, "activation": "tanh", "name": "hidden" }).connect(input))],
        "losses": [new gw.losses.MeanSquaredError()], optimizer, resources, distribution
    });
}

// A smooth function of 8 inputs, which a small network learns.
const samples = (count) => arrayDataset(Array.from({ "length": count }, (_, index) => {
    const x = Array.from({ "length": 8 }, (__, at) => Math.sin(index * 0.37 + at * 1.3));
    return { x, "y": [x.reduce((sum, value, at) => sum + value * (at % 3 - 1), 0) * 0.3] };
}), { "batch": 8, "shuffle": true });

test("in rounds, two resources train whole batches alone and average their weights: they learn, and hold the same weights after a pass", async () => {
    const resources = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const trained = await model(resources, { "mode": "replicas", "syncEvery": 4 });
    const data = samples(128);
    const before = (await trained.evaluate(data)).losses[0];
    await trained.fit(data, { "epochs": 8 });
    // Evaluations go to whichever replica is free: the same loss from each, as they hold the same weights.
    const losses = await Promise.all([0, 1, 2, 3].map(() => trained.evaluate(data)));
    assert.ok(losses.every(({ losses: [loss] }) => loss === losses[0].losses[0]), losses.map(({ losses: [loss] }) => loss).join(", "));
    assert.ok(losses[0].losses[0] < before / 3, `it learns: ${before} -> ${losses[0].losses[0]}`);
    const { mode, resources: work } = trained.distribution();
    assert.equal(mode, "replicas");
    assert.ok(work.every((each) => each.jobs > 0 && each.syncEvery === 4), JSON.stringify(work));
    await trained.dispose();
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});

test("two equal machines train an epoch in rounds at least 1.5 times as fast as one; a slower one trains on fewer batches", async () => {
    const seconds = async (machines, distribution) => {
        const trained = await model(machines.map((each) => each.id), distribution);
        const data = samples(256);
        await trained.fit(data, { "epochs": 1 });
        // The fastest of three epochs: the other test files running beside this one load the CPU
        // unevenly, and an epoch they slow down says nothing of the rounds.
        let took = Infinity;
        for (let epoch = 0; epoch < 3; epoch++) {
            const start = performance.now();
            await trained.fit(data, { "epochs": 1 });
            took = Math.min(took, (performance.now() - start) / 1000);
        }
        const work = trained.distribution().resources;
        await trained.dispose();
        return { took, work };
    };
    // Steps long enough beside the real work of each, which this one thread does for every machine
    // (a busy or slow CPU makes it longer): a ratio of 1.5 needs it under a quarter of a step.
    const one = await machine({ "fixed": 0.025 });
    const alone = await seconds([one], undefined);
    const two = [one, await machine({ "fixed": 0.025 })];
    const both = await seconds(two, { "mode": "replicas", "syncEvery": 8 });
    assert.ok(alone.took / both.took >= 1.5, `one ${alone.took.toFixed(3)} s, two ${both.took.toFixed(3)} s`);
    const slow = await machine({ "fixed": 0.075 });
    const uneven = await seconds([one, slow], { "mode": "replicas", "syncEvery": 8 });
    // Three times as fast: more than one and a half times the batches (a round waits for the last of each).
    assert.ok(uneven.work[0].jobs > 1.5 * uneven.work[1].jobs, JSON.stringify(uneven.work));
    await Promise.all([...two, slow].map((each) => each.remove()));
});

test("syncEvery \"auto\" makes a round longer where the exchange of the weights costs, and the option is checked", async () => {
    // 3000 hidden units: 100 KB of weights, which cost 30 ms there and back on the far machine's
    // link, against a few for a batch.
    const far = await machine({ "fixed": 0.004, "network": { "bandwidth": 10e6, "latency": 0.005 } });
    const near = await machine({ "fixed": 0.004 });
    const trained = await model([near.id, far.id], { "mode": "replicas", "syncEvery": "auto" }, undefined, 3000);
    await trained.fit(samples(1024), { "epochs": 2 });
    const [work] = trained.distribution().resources;
    assert.ok(work.syncEvery > 1, `a round of ${work.syncEvery} batches per resource`);
    assert.ok(work.syncEvery <= Math.floor(0.1 * 128 / 2), "at most a tenth of an epoch");
    await trained.dispose();
    await Promise.all([far.remove(), near.remove()]);
    const resources = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    for (const [distribution, message] of [
        [{ "mode": "replicas", "syncEvery": 0 }, /"distribution.syncEvery" must be a whole number above 0, or "auto"/],
        [{ "mode": "replicas", "syncEvery": 2, "shares": "equal" }, /rounds \("syncEvery"\) do not: each resource trains whole batches/]
    ]) {
        await assert.rejects(model(resources, distribution), message);
    }
    await assert.rejects(model(resources, { "mode": "replicas", "syncEvery": 2 }, new gw.optimizers.SGD({ "accumulationSteps": 2 })), /cannot accumulate gradients/);
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});

test("rounds are the default of \"replicas\", but where a batch is divided: shares, gradientDType, or an optimizer that accumulates", async () => {
    const resources = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    // What each model does: rounds report the batches of a round, a divided batch none.
    const roundsOf = async (made) => {
        await made.fit(samples(32), { "epochs": 1 });
        const work = made.distribution().resources;
        await made.dispose();
        return work.every((each) => each.syncEvery !== undefined);
    };
    assert.equal(await roundsOf(await model(resources, "replicas")), true, "rounds by default");
    assert.equal(await roundsOf(await model(resources, { "mode": "replicas", "shares": "equal" })), false, "shares divide a batch");
    assert.equal(await roundsOf(await model(resources, { "mode": "replicas", "gradientDType": "float16" })), false, "so do smaller gradients");
    const accumulating = () => new gw.optimizers.SGD({ "accumulationSteps": 2 });
    assert.equal(await roundsOf(await model(resources, "replicas", accumulating())), false, "an optimizer that accumulates");
    // An imported model whose file gives such an optimizer: built again with the split step.
    const source = await model([resources[0]], undefined, accumulating());
    const file = await exportBytes(source, { "optimizer": true });
    await source.dispose();
    assert.equal(await roundsOf(await gw.model.import(file, { resources, "distribution": "replicas" })), false, "imported");
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});
