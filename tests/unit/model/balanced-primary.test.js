// Step 6 of the distribution plan, on simulated machines (tests/helpers/machines.js): the primary of
// a model with distribution "replicas" moves to a machine that alone would train faster, with every
// variable; the first resource keeps a copy after every epoch and takes over from it when the moved
// primary is lost; `onLost: "error"`; and the diagnostic "resource-idle" of a resource that gets no
// part of a batch.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset } from "../../helpers/models.js";

// Replicas that divide every batch (balanced training): rounds are the default of "replicas".
const BALANCED = { "mode": "replicas", "syncEvery": 1 };

const L = gw.layers;

// 100 x 200 weights (80 KB: enough for a machine's link to be measured).
function wide(resources, distribution = BALANCED) {
    const input = new L.Input({ "shape": [100] });
    return gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "units": 2, "name": "out" }).connect(new L.Dense({ "units": 200, "activation": "tanh", "name": "hidden" }).connect(input))],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), resources, distribution
    });
}

const samples = (count) => arrayDataset(Array.from({ "length": count }, (_, index) => ({ "x": Array.from({ "length": 100 }, (__, at) => Math.sin(index * 0.3 + at)), "y": [Math.cos(index), Math.sin(index * 0.5)] })), { "batch": 8 });
const first = (model) => model.distribution().resources[0].resource;

test("the primary moves to a machine that alone trains faster, with every variable; the first resource takes over from its copy when it is lost", async () => {
    // The first machine takes 40 ms for a share; the other 2 ms, behind a link whose latency makes
    // every exchange of gradients and weights cost about as much again.
    const slow = await machine({ "fixed": 0.04 });
    const fast = await machine({ "fixed": 0.002, "network": { "bandwidth": 50e6, "latency": 0.002 } });
    const model = await wide([slow.id, fast.id]);
    const data = samples(64);
    await model.fit(data, { "epochs": 3 });
    assert.equal(first(model), fast.id, "the fast machine is the primary now");
    assert.deepEqual(model.distribution().resources.map(({ resource }) => resource).sort(), [slow.id, fast.id].sort());
    const before = (await model.evaluate(data)).losses[0];
    await model.fit(data, { "epochs": 2 });
    const after = (await model.evaluate(data)).losses[0];
    assert.ok(after < before, `it trains on: ${before} -> ${after}`);
    // The moved primary is lost: the first resource takes over from the copy of the last epoch.
    const weights = await model.getWeights();
    const saved = [...await weights["hidden/kernel"].data()];
    Object.values(weights).forEach((tensor) => tensor.dispose());
    fast.lose();
    await model.fit(data, { "epochs": 1 });
    assert.equal(first(model), slow.id);
    const later = await model.getWeights();
    assert.notDeepEqual([...await later["hidden/kernel"].data()], saved, "an epoch more from the copy");
    Object.values(later).forEach((tensor) => tensor.dispose());
    await model.dispose();
    await Promise.all([slow.remove(), fast.remove()]);
});

test("with onLost \"error\", a lost resource fails training as without distribution; \"continue\" goes on", async () => {
    for (const onLost of ["error", "continue"]) {
        const local = await gw.backend.addResource({ "backend": CPU.name });
        const other = await machine({});
        const model = await wide([local, other.id], { "mode": "replicas", "shares": "equal", onLost });
        await model.fit(samples(16), { "epochs": 1 });
        other.lose();
        const training = model.fit(samples(16), { "epochs": 1 });
        if (onLost === "error") {
            await assert.rejects(training, gw.errors.ResourceLostError);
        } else {
            await training;
        }
        await model.dispose();
        await other.remove();
        await gw.backend.removeResource(local);
    }
    await assert.rejects(gw.model.create({ "inputs": [], "outputs": [], "distribution": { "mode": "replicas", "onLost": "retry" } }), /"distribution.onLost" must be "continue" or "error"/);
});

test("a resource that gets no part of a batch has the diagnostic resource-idle, which says what a part costs there", async () => {
    const local = await gw.backend.addResource({ "backend": CPU.name });
    const slow = await machine({ "fixed": 0.06 });
    const model = await wide([local, slow.id]);
    await model.fit(samples(160), { "epochs": 1 });
    const { resources } = model.distribution();
    assert.equal(resources[1].share, 0, "the slow machine gets nothing");
    const [idle] = model.diagnostics(slow.id).filter(({ code }) => code === "resource-idle");
    assert.equal(idle.level, "info");
    assert.match(idle.message, new RegExp(`Resource "${slow.id}" gets no part of a training batch: a part there takes [\\d.]+ ms however small`));
    assert.equal(model.diagnostics(local).filter(({ code }) => code === "resource-idle").length, 0);
    await model.dispose();
    await slow.remove();
    await gw.backend.removeResource(local);
});
