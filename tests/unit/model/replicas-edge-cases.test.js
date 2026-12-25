// Bugs found in models on several resources as replicas (distribution: "replicas"), each with its
// test. Shares by speed made a model with a BatchNormalization train differently from run to run
// (step 19 of the distribution plan, found 2026-12-18): the division each batch took followed the
// measured times, and decided which samples each share normalized together. Such a model's batches
// are now in groups, those of equal shares, of which a resource computes whole ones.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

const samples = waveSamples(40);
const SPEED = { "mode": "replicas", "syncEvery": 1 };
const EQUAL = { "mode": "replicas", "shares": "equal" };

// The chain of step 19: a Dense layer, a BatchNormalization (and a Dropout, with `drop`), two Dense
// layers; trained on `resources` (ids) for three epochs of batches of 16, then evaluated: its losses,
// metrics and evaluation, the shares it ended with, and each resource's notes "resource-idle".
async function trainOn(resources, distribution, drop = false) {
    const dense = (units, seed, activation) => new gw.layers.Dense({ units, activation, "kernelInitializer": new gw.initializers.HeNormal({ seed }) });
    const input = new gw.layers.Input({ "shape": [8] });
    const normed = new gw.layers.BatchNormalization({}).connect(dense(16, 1, "relu").connect(input));
    const hidden = drop ? new gw.layers.Dropout({ "rate": 0.2, "seed": 3 }).connect(normed) : normed;
    const model = await gw.model.create({
        "inputs": [input], "outputs": [dense(2, 2).connect(dense(16, 3, "tanh").connect(hidden))], resources, distribution,
        "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const data = () => arrayDataset(samples, { "batch": 16 });
    const logs = await model.fit(data(), { "epochs": 3 });
    const evaluation = await model.evaluate(data());
    const { "resources": work } = model.distribution();
    const idle = resources.map((id) => model.diagnostics(id).filter(({ code }) => code === "resource-idle"));
    await model.dispose();
    return { "losses": logs.map((log) => log.losses.train[0]), "metrics": logs.map((log) => log.metrics.train[0]), "evaluation": evaluation.losses, work, idle };
}

// The same on two new "js" resources, removed afterwards.
async function trainOnTwo(distribution, drop) {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    try {
        return await trainOn(ids, distribution, drop);
    } finally {
        await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
    }
}

// A metric's accumulators are each resource's, added up at the end: in another order where a
// resource computed several groups.
const close = (actual, expected) => actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= 1e-9 * Math.abs(expected[index]), `${value} against ${expected[index]}`));

test("replicas whose shares follow their speed train a model with a normalization the same in every run: as equal shares, bit for bit", async () => {
    // Before, the second division measured gave the faster resource 12 samples of 16 and the other
    // 4, which resource that was decided by timing: one of two losses in the second epoch.
    for (const drop of [false, true]) {
        const equal = await trainOnTwo(EQUAL, drop);
        for (let run = 0; run < 3; run++) {
            const speed = await trainOnTwo(SPEED, drop);
            const what = `run ${run}${drop ? ", with a Dropout" : ""}`;
            assert.deepEqual(speed.losses, equal.losses, what);
            assert.deepEqual(speed.evaluation, equal.evaluation, what);
            close(speed.metrics, equal.metrics);
        }
    }
});

test("in groups, the shares still follow the speed: a machine that would only slow the other down gets no group", async () => {
    // Ten times slower per sample: a group of 8 there takes 80 ms, both groups here 16.
    const machines = [await machine({ "each": 0.001 }), await machine({ "each": 0.01 })];
    try {
        const speed = await trainOn(machines.map(({ id }) => id), SPEED);
        const [fast, slow] = speed.work;
        assert.equal(slow.measuring, false);
        assert.deepEqual([fast.share, slow.share], [1, 0]);
        // Its note says what a part costs there. Measured at one size, a group's, the cost is all
        // per sample: the note said "takes 0.00 ms however small" first.
        assert.equal(speed.idle[0].length, 0);
        assert.match(speed.idle[1][0].message, /gets no part of a training batch: a part there takes [\d.]+ ms per sample, which would make/);
        // Machines compute as local "js" resources do (helpers/machines.js), bit for bit.
        assert.deepEqual(speed.losses, (await trainOnTwo(EQUAL)).losses);
    } finally {
        await Promise.all(machines.map((each) => each.remove()));
    }
});

// Fixed bugs of rounds (syncEvery above 1): onBatchEnd was never called, and a fit() stopped in
// the middle of a round left the round open, each replica with weights of its own, so that
// evaluations answered from whichever was free.
test("in rounds, onBatchEnd is called for every batch, and a fit() that is stopped leaves the replicas with the same weights", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    const run = async (stopAfter) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const model = await gw.model.create({
            "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(new gw.layers.Dense({ "units": 16, "activation": "tanh" }).connect(input))],
            "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }), "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 8 }
        });
        const controller = new AbortController();
        let batches = 0;
        await model.fit(arrayDataset(waveSamples(128), { "batch": 8 }), { "epochs": 1, "signal": controller.signal, "callbacks": { "onBatchEnd": () => {
            if (++batches === stopAfter) {
                controller.abort();
            }
        } } });
        const losses = [];
        for (let round = 0; round < 4; round++) {
            losses.push(...(await Promise.all([0, 1, 2].map(() => model.evaluate(arrayDataset(waveSamples(128), { "batch": 8 }))))).map((each) => each.losses[0]));
        }
        await model.dispose();
        return { batches, "distinct": new Set(losses).size };
    };
    assert.deepEqual(await run(Infinity), { "batches": 16, "distinct": 1 });
    const stopped = await run(5);
    assert.ok(stopped.batches >= 5 && stopped.batches < 16, `${stopped.batches} batches`);
    assert.equal(stopped.distinct, 1);
    await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
});
