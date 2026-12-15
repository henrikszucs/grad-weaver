// A phase's `every` (src/model/phase-cycle.js): the phases' cycle spans as many batches as the
// largest `every`, and a phase runs on the last `every` batches of it, so a critic with
// `every: 3` is updated on three batches and the generator on the third, after it. A phase
// trains as a model of its own on the batches it runs on, bit for bit, with its own count of
// updates for its learning rate and its accumulated gradients; the cycle goes on over epochs and
// checkpoints; the logs are means over the batches a phase ran on; on several resources.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";
import { adam, adversaries, assertSameWeights, assertWeightsClose, oneNetwork, resourcesOf, samples, sgd, twoNetworks, wantedOf, weightsOf } from "./phase-models.js";

const ids = await resourcesOf(2);
const headerOf = (bytes) => JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));
// Seven batches an epoch: a cycle of three goes on over the epochs.
const SEVEN = { "count": 28, "batch": 4 };
// A rate that falls with the optimizer's own updates.
const falling = (step) => 0.02 / (1 + step);

// Two networks as phases, running every `every[i]` batches of a cycle.
function cycled(every, optimizers = [sgd(), adam({ "learningRate": falling })], more = {}) {
    const options = twoNetworks(optimizers, more);
    options.phases.forEach((phase, index) => {
        phase.every = every[index];
    });
    return options;
}

test("a phase with every: 3 trains on every batch, the other on each third, as models of their own on those batches, bit for bit", async () => {
    for (const steps of [{}, { "accumulationSteps": 2 }]) {
        const label = JSON.stringify(steps);
        const phased = await gw.model.create(cycled([3, 1], [sgd(steps), adam({ "learningRate": falling, ...steps })]));
        const logs = await phased.fit(samples(SEVEN), { "epochs": 2 });
        const first = await gw.model.create(oneNetwork("a", sgd(steps)));
        const alone = await first.fit(samples({ ...SEVEN, "phased": false }), { "epochs": 2 });
        // The second network on the batches the cycle gives it: the third of each three, counted
        // over both epochs (batches 2 and 5 of the first, 1 and 4 of the second).
        const second = await gw.model.create(oneNetwork("b", adam({ "learningRate": falling, ...steps })));
        const thirds = [];
        for (const batches of [[2, 5], [1, 4]]) {
            thirds.push(...await second.fit(samples({ ...SEVEN, "phased": false, batches }), { "epochs": 1 }));
        }
        assertSameWeights(await weightsOf(phased, "a"), await weightsOf(first), `every batch, ${label}`);
        assertSameWeights(await weightsOf(phased, "b/"), await weightsOf(second), `every third batch, ${label}`);
        // A phase's loss of an epoch is its mean over the batches it ran on.
        assert.deepEqual(logs.map((epoch) => epoch.losses.train), alone.map((epoch, index) => [epoch.losses.train[0], thirds[index].losses.train[0]]), label);
        // evaluate() measures every objective on every batch.
        assert.deepEqual((await phased.evaluate(samples(SEVEN))).losses, [(await first.evaluate(samples({ ...SEVEN, "phased": false }))).losses[0], (await second.evaluate(samples({ ...SEVEN, "phased": false }))).losses[0]], label);
        await Promise.all([phased, first, second].map((model) => model.dispose()));
    }
});

test("every: 1 everywhere is a model without it; the phase with fewer runs acts on the cycle's last batches; a batch's logs", async () => {
    const plain = await gw.model.create(twoNetworks());
    const ones = await gw.model.create(cycled([1, 1], [sgd(), adam()]));
    assert.deepEqual(await ones.fit(samples(), { "epochs": 2 }), await plain.fit(samples(), { "epochs": 2 }));
    assertSameWeights(await weightsOf(ones), await weightsOf(plain), "every: 1");
    assert.equal(headerOf(await exportBytes(ones)).format, 3);
    // A cycle of three: the second phase on every batch, the first on the last two of each three.
    const model = await gw.model.create(cycled([2, 3], [sgd(), adam()], { "metrics": [new gw.metrics.MeanAbsoluteError({ "output": 1 })] }));
    const targets = (index) => [wantedOf(index)];
    const ran = [];
    const logs = await model.fit(samples({ "count": 32, "batch": 4, targets }), { "epochs": 1, "callbacks": { "onBatchEnd": (batch, { losses }) => ran.push(losses.map((loss) => loss !== 0)) } });
    assert.deepEqual(ran, [0, 1, 2, 3, 4, 5, 6, 7].map((batch) => [batch % 3 > 0, true]));
    // The metrics count every batch, in the step of the first phase that runs on every batch:
    // here the second, as a model of its own counts them.
    const counted = await gw.model.create(oneNetwork("b", adam(), { "metrics": [new gw.metrics.MeanAbsoluteError()] }));
    const expected = await counted.fit(samples({ "count": 32, "batch": 4, "phased": false }), { "epochs": 1 });
    assertSameWeights(await weightsOf(model, "b/"), await weightsOf(counted), "every batch");
    assert.deepEqual(logs[0].metrics.train, expected[0].metrics.train);
    assert.equal(logs[0].losses.train[1], expected[0].losses.train[0]);
    const part = await gw.model.create(oneNetwork("a", sgd()));
    const [two] = await part.fit(samples({ "count": 32, "batch": 4, "phased": false, "batches": [1, 2, 4, 5, 7] }), { "epochs": 1 });
    assertSameWeights(await weightsOf(model, "a"), await weightsOf(part), "two of three");
    assert.equal(logs[0].losses.train[0], two.losses.train[0]);
    await Promise.all([plain, ones, model, counted, part].map((each) => each.dispose()));
});

test("a checkpoint in the middle of a cycle resumes bit for bit; a file with `every` is format 4", async () => {
    const make = () => gw.model.create(cycled([3, 1], [sgd({ "accumulationSteps": 2 }), adam({ "accumulationSteps": 2 })]));
    const whole = await make();
    await whole.fit(samples(SEVEN), { "epochs": 4 });
    const stopped = await make();
    await stopped.fit(samples(SEVEN), { "epochs": 1 });
    const bytes = await exportBytes(stopped, { "optimizer": true });
    const header = headerOf(bytes);
    assert.deepEqual([header.format, header.training.step, header.model.phases.map((phase) => phase.every)], [4, 7, [3, undefined]]);
    const resumed = await gw.model.import(bytes);
    await resumed.fit(samples(SEVEN), { "epochs": 3 });
    assertSameWeights(await weightsOf(resumed), await weightsOf(whole), "resumed");
    assert.equal(headerOf(await exportBytes(resumed)).format, 4);
    // A reader of formats 1 to 3 refuses the file by its format; a format that does not fit is damaged.
    const as = (format, change = () => {}) => {
        const edited = { ...header, format };
        change(edited);
        const text = new TextEncoder().encode(JSON.stringify(edited));
        const size = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
        const file = new Uint8Array(12 + text.length + bytes.length - 12 - size);
        file.set(bytes.subarray(0, 8));
        new DataView(file.buffer).setUint32(8, text.length, true);
        file.set(text, 12);
        file.set(bytes.subarray(12 + size), 12 + text.length);
        return file;
    };
    await assert.rejects(gw.model.import(as(3)), /The model file is damaged: it is of format 3, which holds no phase's "every", but has one/);
    await assert.rejects(gw.model.import(as(4, (edited) => {
        edited.model = { ...edited.model, "phases": edited.model.phases.map(({ every, ...phase }) => phase) };
    })), /The model file is damaged: it is of format 4, but has no phase's "every", which only it holds/);
    await assert.rejects(gw.model.import(as(4, (edited) => {
        edited.model = { ...edited.model, "phases": edited.model.phases.map((phase) => ({ ...phase, "every": 1.5 })) };
    })), /The model file is damaged: its phases/);
    await Promise.all([whole, stopped, resumed].map((model) => model.dispose()));
});

test("a critic with every: 2 and its generator on several resources every way, as on one", async () => {
    const trained = async (more = {}) => {
        const options = adversaries(() => more);
        options.phases[0].every = 2;
        const model = await gw.model.create(options);
        const logs = await model.fit(samples({ "count": 20, "batch": 4 }), { "epochs": 3 });
        const result = { "weights": await weightsOf(model), "losses": logs.map((epoch) => epoch.losses.train), "evaluated": (await model.evaluate(samples())).losses };
        await model.dispose();
        return result;
    };
    const one = await trained();
    const each = await gw.model.create(adversaries());
    await each.fit(samples({ "count": 20, "batch": 4 }), { "epochs": 3 });
    assert.notDeepEqual(await weightsOf(each, "generator"), Object.fromEntries(Object.entries(one.weights).filter(([name]) => name.startsWith("generator"))));
    await each.dispose();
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
            const there = await trained(more);
            assertWeightsClose(there.weights, one.weights, 1e-5, label);
            there.losses.flat().forEach((loss, index) => assert.ok(Math.abs(loss - one.losses.flat()[index]) < 1e-5, `${label}: loss ${index}`));
        }
        // In rounds each resource keeps its own place in the cycle, on the batches it is given.
        const rounds = await trained({ "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 2 } });
        assert.ok(Object.values(rounds.weights).flat().every(Number.isFinite) && rounds.losses.flat().every(Number.isFinite));
    } finally {
        await remote.remove();
    }
});

test("an `every` that is no whole number above 0 is refused by name", async () => {
    for (const every of [0, 1.5, -1, "2", null]) {
        await assert.rejects(gw.model.create(cycled([every, 1])), /model\.create\(\): the "every" of phase "first" must be a whole number above 0: how many of a cycle's batches the phase runs on\./);
    }
});
