// A model on several resources as a load balancer (distribution: "replicas",
// src/model/distribution/): training gives a slower machine less of each batch, and one that would
// only slow the others down nothing; predictions and the batches of an evaluation go to whichever
// machine is free; and a machine that is lost is done without. On machines of a known speed
// (helpers/machines.js), so that what each should get is known too.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";
import { machine } from "../../helpers/machines.js";

// Replicas that divide every batch (balanced training): rounds are the default of "replicas".
const BALANCED = { "mode": "replicas", "syncEvery": 1 };

const samples = waveSamples(64);
// `batches` batches of 32 samples.
const datasetOf = (batches) => arrayDataset(Array.from({ "length": 32 * batches }, (_, index) => samples[index % 64]), { "batch": 32 });

async function modelOn(resources, distribution) {
    const input = new gw.layers.Input({ "name": "in", "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, distribution, "metrics": [new gw.metrics.MeanAbsoluteError({ "name": "error" })],
        "losses": [new gw.losses.MeanSquaredError({ "name": "squares" })], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

const close = (actual, expected, tolerance = 1e-5) => assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${actual} is not ${expected}`);
const shareOf = (model, id) => model.distribution().resources.find(({ resource }) => resource === id).share;

test("a machine half as fast gets about a third of each batch, and the training is the same within float32", async () => {
    // Delays long enough to stay above what a busy machine adds to timers (the test runner runs
    // files side by side), and a share within a band around a third. At 3 and 6 ms a sample, a
    // full run (npm run test:all, 2026-12-20) once gave the slow one nothing: twice those now.
    const machines = [await machine({ "each": 0.006 }), await machine({ "each": 0.012 })];
    const model = await modelOn(machines.map(({ id }) => id), BALANCED);
    assert.equal(model.distribution().resources[0].measuring, true);
    const logs = await model.fit(datasetOf(24), { "epochs": 1 });
    const { mode, resources } = model.distribution();
    assert.equal(mode, "replicas");
    assert.equal(resources[0].measuring, false);
    assert.ok(resources[1].share >= 0.22 && resources[1].share <= 0.46, `the slow one's share is ${resources[1].share}`);
    close(resources[0].share + resources[1].share, 1);
    const local = await gw.backend.addResource({ "backend": "js" });
    const alone = await modelOn([local]);
    const [expected] = await alone.fit(datasetOf(24), { "epochs": 1 });
    close(logs[0].losses.train[0], expected.losses.train[0]);
    close(logs[0].metrics.train[0], expected.metrics.train[0]);
    await model.dispose();
    await alone.dispose();
    await gw.backend.removeResource(local);
    await Promise.all(machines.map((each) => each.remove()));
});

test("a machine whose exchange takes longer than the whole batch elsewhere gets nothing, and no weights", async () => {
    const machines = [await machine({ "each": 0.0003 }), await machine({ "fixed": 0.04, "each": 0.0003 })];
    const model = await modelOn(machines.map(({ id }) => id), BALANCED);
    await model.fit(datasetOf(14), { "epochs": 1 });
    assert.equal(shareOf(model, machines[0].id), 1);
    assert.equal(shareOf(model, machines[1].id), 0);
    const before = machines[1].steps.gradients;
    await model.fit(datasetOf(6), { "epochs": 1 });
    assert.equal(machines[1].steps.gradients, before);
    // It is given them once it has a job: the evaluation is as the fast one's alone.
    const evaluation = await model.evaluate(datasetOf(6));
    const loaded = await gw.model.import(await exportBytes(model), { "resources": [machines[0].id] });
    const expected = await loaded.evaluate(datasetOf(6));
    assert.ok(machines[1].steps.evaluate > 0);
    close(evaluation.losses[0], expected.losses[0]);
    close(evaluation.metrics[0], expected.metrics[0]);
    await model.dispose();
    await loaded.dispose();
    await Promise.all(machines.map((each) => each.remove()));
});

test("the batches of an evaluation go to whichever machine is free: the faster does more of them", async () => {
    const machines = [await machine({ "fixed": 0.01 }), await machine({ "fixed": 0.02 })];
    const ids = machines.map(({ id }) => id);
    const model = await modelOn(ids, BALANCED);
    const { losses, metrics } = await model.evaluate(datasetOf(45));
    const [fast, slow] = machines.map(({ steps }) => steps.evaluate);
    assert.equal(fast + slow, 45);
    assert.ok(slow >= 10 && slow <= 20, `the slow one did ${slow} of 45 batches`);
    assert.deepEqual(model.distribution().resources.map(({ jobs }) => jobs), [fast, slow]);
    const alone = await modelOn([ids[0]]);
    const expected = await alone.evaluate(datasetOf(45));
    close(losses[0], expected.losses[0]);
    close(metrics[0], expected.metrics[0]);
    await model.dispose();
    await alone.dispose();
    await Promise.all(machines.map((each) => each.remove()));
});

test("two equal machines evaluate and predict nearly twice as fast as one", async () => {
    // Steps of 40 ms, so that the machines' time outweighs this process's own work around them,
    // which other test files beside this one lengthen (at 20 ms, under npm run test:all, one
    // machine took 906 ms and two 569: 1.59 times, where alone it is nearer 2).
    const machines = [await machine({ "fixed": 0.04 }), await machine({ "fixed": 0.04 })];
    const ids = machines.map(({ id }) => id);
    const seconds = [];
    for (const resources of [[ids[0]], ids]) {
        const model = await modelOn(resources, BALANCED);
        using probe = new gw.data.Tensor(samples.slice(0, 4).flatMap(({ x }) => x), [4, 8]);
        // The fastest of three: the other test files running beside this one load the CPU
        // unevenly, and a run they slow down says nothing of the balance (under `npm run test:all`
        // one run of two machines took 1.2 times one's, where alone it takes half).
        let fastest = Infinity;
        for (let run = 0; run < 3; run++) {
            const start = performance.now();
            await model.evaluate(datasetOf(20));
            const outputs = await Promise.all(Array.from({ "length": 20 }, () => model.predict(probe)));
            fastest = Math.min(fastest, performance.now() - start);
            const [first] = await Promise.all(outputs.map((output) => output.data()));
            for (const output of outputs) {
                assert.deepEqual(await output.data(), first);
                output.dispose();
            }
        }
        seconds.push(fastest);
        await model.dispose();
    }
    assert.ok(seconds[0] / seconds[1] > 1.6, `${seconds[0]} ms on one, ${seconds[1]} ms on two`);
    assert.ok(machines[1].steps.predict >= 8);
    await Promise.all(machines.map((each) => each.remove()));
});

test("predictions see the weights of the training before them, and training waits for them", async () => {
    const machines = [await machine({ "fixed": 0.003 }), await machine({ "fixed": 0.003 })];
    const model = await modelOn(machines.map(({ id }) => id), BALANCED);
    using probe = new gw.data.Tensor(samples.slice(0, 4).flatMap(({ x }) => x), [4, 8]);
    const many = () => Promise.all(Array.from({ "length": 6 }, async () => {
        const output = await model.predict(probe);
        const values = await output.data();
        output.dispose();
        return values;
    }));
    // Called at once: in their order, each group beside each other.
    const [before, , after] = await Promise.all([many(), model.fit(datasetOf(3), { "epochs": 1 }), many()]);
    [before, after].forEach((group) => group.forEach((values) => assert.deepEqual(values, group[0])));
    assert.notDeepEqual(before[0], after[0]);
    assert.deepEqual((await many())[0], after[0]);
    await model.dispose();
    await Promise.all(machines.map((each) => each.remove()));
});

test("a machine that is lost is done without: in training, an evaluation and a prediction", async () => {
    for (const when of ["training", "evaluation", "prediction"]) {
        const machines = [await machine({ "fixed": 0.004 }), await machine({ "fixed": 0.004 })];
        const ids = machines.map(({ id }) => id);
        const model = await modelOn(ids, { "mode": "replicas", "shares": "equal" });
        const alone = await modelOn([ids[0]], BALANCED);
        using probe = new gw.data.Tensor(samples.slice(0, 4).flatMap(({ x }) => x), [4, 8]);
        // Unplugged while it computes.
        const unplug = () => setTimeout(() => machines[1].lose(), 22);
        if (when === "training") {
            unplug();
            const [log] = await model.fit(datasetOf(12), { "epochs": 1 });
            const [expected] = await alone.fit(datasetOf(12), { "epochs": 1 });
            close(log.losses.train[0], expected.losses.train[0]);
            const [next] = await model.fit(datasetOf(4), { "epochs": 1 });
            assert.ok(Number.isFinite(next.metrics.train[0]));
        } else if (when === "evaluation") {
            unplug();
            const { losses, metrics } = await model.evaluate(datasetOf(16));
            const expected = await alone.evaluate(datasetOf(16));
            close(losses[0], expected.losses[0]);
            // Those that the lost one had counted too: the evaluation ran again.
            close(metrics[0], expected.metrics[0]);
        } else {
            unplug();
            const outputs = await Promise.all(Array.from({ "length": 16 }, () => model.predict(probe)));
            assert.equal(outputs.length, 16);
            outputs.forEach((output) => output.dispose());
        }
        assert.deepEqual(model.distribution().resources.map(({ resource }) => resource).includes(ids[0]), true);
        await model.evaluate(datasetOf(2));
        assert.deepEqual(model.distribution().resources.map(({ resource }) => resource), [ids[0]]);
        await model.dispose();
        await alone.dispose();
        await Promise.all(machines.map((each) => each.remove()));
    }
});

test("shares that are given are the same in every run; equal ones are those of a model without the option", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" })];
    const train = async (distribution) => {
        const model = await modelOn(ids, distribution);
        const logs = await model.fit(datasetOf(5), { "epochs": 2 });
        const result = { logs, "checkpoint": await exportBytes(model, { "optimizer": true }) };
        const shares = model.distribution().resources.map(({ share }) => share);
        await model.dispose();
        return { result, shares };
    };
    const uneven = { "mode": "replicas", "shares": [3, 1] };
    const first = await train(uneven);
    assert.deepEqual(first.shares, [0.75, 0.25]);
    assert.deepEqual((await train(uneven)).result, first.result);
    const equal = await train({ "mode": "replicas", "shares": "equal" });
    assert.deepEqual(equal.result, (await train(undefined)).result);
    for (const [shares, message] of [[[1], /per resource/], [[0, 0], /not all 0/], [[-1, 2], /0 or more/], ["fast", /"speed"/]]) {
        await assert.rejects(modelOn(ids, { "mode": "replicas", shares }), message);
    }
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});

test("a local CPU beside a faster machine does not hold it up", async () => {
    const fast = await machine({ "fixed": 0.002 });
    const local = await gw.backend.addResource({ "backend": "js" });
    const model = await modelOn([fast.id, local], BALANCED);
    const { losses } = await model.evaluate(datasetOf(30));
    const { resources } = model.distribution();
    assert.equal(resources[0].jobs + resources[1].jobs, 30);
    assert.ok(resources[0].jobs > 0);
    const alone = await modelOn([local]);
    close(losses[0], (await alone.evaluate(datasetOf(30))).losses[0]);
    await model.dispose();
    await alone.dispose();
    await fast.remove();
    await gw.backend.removeResource(local);
});
