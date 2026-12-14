// What a model with phases (src/model/build/phases.js) takes beside its phases: `metrics`, each
// measuring a model output against a target that the dataset gives for the measured outputs
// alone, and optimizers that accumulate gradients (`accumulationSteps`). A metric counts as the
// same metric of a model with a loss does, bit for bit, and leaves training as it was; on several
// resources, in sections, on another instance and from a file too. `sampleWeights` and
// `generation` stay refused by name.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";
import { adam, adversaries, assertSameWeights, assertWeightsClose, oneNetwork, resourcesOf, samples, sgd, twoNetworks, wantedOf, weightsOf } from "./phase-models.js";

const M = gw.metrics;
const ids = await resourcesOf(2);

// The critic's scores as outputs beside the generator's drawing, each with metrics: the score of
// a real sample against 1, of a made one against 0. The drawing has no metric, so no target.
const scored = (more = {}) => ({ made, ofReal, ofMade }) => ({
    "outputs": [made, ofReal, ofMade],
    "metrics": [new M.MeanAbsoluteError({ "output": 1, "name": "ofReal" }), new M.BinaryAccuracy({ "output": 2, "name": "told" }), new M.MeanAbsoluteError({ "output": 2, "name": "ofMade" })],
    ...more
});
const targets = () => [[1], [0]];

async function trained(more = {}, data = samples({ targets })) {
    const model = await gw.model.create(adversaries(scored(more)));
    const logs = await model.fit(data, { "epochs": 3, "validationData": data });
    const result = { "weights": await weightsOf(model), "metrics": logs.map((epoch) => epoch.metrics), "evaluated": await model.evaluate(data) };
    await model.dispose();
    return result;
}

test("a metric of a model with phases counts as that of a model with a loss, bit for bit, for the measured output alone", async () => {
    // Output 1, the network "b", is measured: its target is the sample's one "y".
    const metrics = () => [new M.MeanAbsoluteError({ "output": 1, "name": "error" })];
    const data = samples({ "targets": (index) => [wantedOf(index)] });
    const phased = await gw.model.create(twoNetworks([sgd(), adam()], { "metrics": metrics() }));
    const logs = await phased.fit(data, { "epochs": 3 });
    const alone = await gw.model.create(oneNetwork("b", adam(), { "metrics": [new M.MeanAbsoluteError()] }));
    const expected = await alone.fit(samples({ "phased": false }), { "epochs": 3 });
    logs.forEach((epoch, index) => assertSameValues(epoch.metrics.train, expected[index].metrics.train, `epoch ${index}`));
    const evaluated = await phased.evaluate(data);
    assertSameValues(evaluated.metrics, (await alone.evaluate(samples({ "phased": false }))).metrics, "evaluate()");
    assert.equal(evaluated.losses.length, 2);

    // The metrics change nothing of the training.
    const plain = await gw.model.create(twoNetworks());
    await plain.fit(samples(), { "epochs": 3 });
    assertSameWeights(await weightsOf(phased), await weightsOf(plain), "with and without metrics");
    // early stopping watches a metric by its name, as of any model.
    const watched = await phased.fit(data, { "epochs": 3, "validationData": data, "earlyStopping": { "monitor": "error", "mode": "min", "patience": 1 } });
    assert.ok(watched.length >= 1 && watched.every((epoch) => epoch.metrics.val.length === 1));
    await Promise.all([phased, alone, plain].map((model) => model.dispose()));
});

test("a GAN reports metrics of its critic's scores: on two resources, in sections and on another instance as on one", async () => {
    const one = await trained();
    assert.deepEqual(one.metrics.map((epoch) => [epoch.train.length, epoch.val.length]), [[3, 3], [3, 3], [3, 3]]);
    assert.equal(one.evaluated.metrics.length, 3);
    assert.ok(one.evaluated.metrics[1] >= 0 && one.evaluated.metrics[1] <= 1, "an accuracy");
    const plain = await gw.model.create(adversaries());
    await plain.fit(samples(), { "epochs": 3 });
    assertSameWeights(one.weights, await weightsOf(plain), "with and without metrics");
    await plain.dispose();

    const close = (actual, label) => {
        assertWeightsClose(actual.weights, one.weights, 1e-6, label);
        actual.evaluated.metrics.forEach((value, index) => assert.ok(Math.abs(value - one.evaluated.metrics[index]) <= 1e-6, `${label}: metric ${index}`));
        actual.metrics.forEach((epoch, at) => epoch.train.forEach((value, index) => assert.ok(Math.abs(value - one.metrics[at].train[index]) <= 1e-6, `${label}: epoch ${at}, metric ${index}`)));
    };
    close(await trained({ "resources": ids }), "two resources");
    close(await trained({ "resources": ids, "distribution": { "mode": "replicas", "shares": [1, 3] } }), "shares");
    assert.deepEqual(await trained({ "resources": ids, "distribution": "sections" }), one);
    const remote = await machine();
    try {
        assert.deepEqual(await trained({ "resources": [remote.id] }), one);
        close(await trained({ "resources": [remote.id, ids[0]] }), "another instance and this one");
    } finally {
        await remote.remove();
    }
});

test("a saved model with phases keeps its metrics and their targets, and a checkpoint resumes bit for bit", async () => {
    const data = samples({ targets });
    const whole = await gw.model.create(adversaries(scored()));
    const logs = await whole.fit(data, { "epochs": 4 });
    const stopped = await gw.model.create(adversaries(scored()));
    await stopped.fit(data, { "epochs": 2 });
    const bytes = await exportBytes(stopped, { "optimizer": true });
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));
    assert.deepEqual(header.model.targets, ["target:1", "target:2"]);
    assert.deepEqual(header.model.metrics.names, ["ofReal", "told", "ofMade"]);
    const resumed = await gw.model.import(bytes);
    const more = await resumed.fit(data, { "epochs": 2 });
    assertSameWeights(await weightsOf(resumed), await weightsOf(whole), "resumed");
    assert.deepEqual(more.map((epoch) => epoch.metrics), logs.slice(2).map((epoch) => epoch.metrics));
    await assert.rejects(gw.model.import(bytes, { "metrics": [new M.MeanAbsoluteError()] }), /trains in phases/);
    await Promise.all([whole, stopped, resumed].map((model) => model.dispose()));
});

test("phases whose optimizers accumulate gradients train as two models that do, bit for bit, on one resource and on several", async () => {
    const steps = { "accumulationSteps": 2 };
    const remote = await machine();
    try {
        for (const more of [{}, { "resources": ids }, { "resources": [remote.id] }, { "resources": [ids[0], remote.id], "distribution": { "mode": "replicas", "shares": [1, 3] } }]) {
            const label = JSON.stringify(more);
            // Seven batches: the last group goes on in the next epoch.
            const phased = await gw.model.create(twoNetworks([sgd(steps), adam(steps)], more));
            await phased.fit(samples({ "count": 14, "batch": 2 }), { "epochs": 2 });
            const first = await gw.model.create(oneNetwork("a", sgd(steps), more));
            const second = await gw.model.create(oneNetwork("b", adam(steps), more));
            await first.fit(samples({ "count": 14, "batch": 2, "phased": false }), { "epochs": 2 });
            await second.fit(samples({ "count": 14, "batch": 2, "phased": false }), { "epochs": 2 });
            assertSameWeights(await weightsOf(phased, "a"), await weightsOf(first), `the first phase, ${label}`);
            assertSameWeights(await weightsOf(phased, "b/"), await weightsOf(second), `the second phase, ${label}`);
            // Two batches of four to an update train as one batch of eight.
            const large = await gw.model.create(twoNetworks());
            await large.fit(samples({ "count": 16, "batch": 8 }), { "epochs": 2 });
            const small = await gw.model.create(twoNetworks([sgd(steps), adam(steps)], more));
            await small.fit(samples({ "count": 16, "batch": 4 }), { "epochs": 2 });
            assertWeightsClose(await weightsOf(small), await weightsOf(large), 1e-5, `as one large batch, ${label}`);
            await Promise.all([phased, first, second, large, small].map((model) => model.dispose()));
        }
    } finally {
        await remote.remove();
    }
});

test("what a model with phases does not take is refused by name", async () => {
    const refused = (options, pattern) => assert.rejects(gw.model.create(options), pattern);
    await refused(twoNetworks([sgd({ "accumulationSteps": 2 }), adam()]), /The optimizers of a model's phases need the same "accumulationSteps", but have 2, 1/);
    await refused(twoNetworks(undefined, { "sampleWeights": true }), /a model with "phases" takes no "sampleWeights"/);
    await refused(twoNetworks(undefined, { "generation": true }), /a model with "phases" takes no "generation"/);
    await refused(twoNetworks(undefined, { "metrics": [new M.MeanAbsoluteError({ "output": 2 })] }), /measures output 2, but the model has 2 output\(s\)/);
    await refused(twoNetworks(undefined, { "metrics": [new M.MeanAbsoluteError({ "name": "error" }), new M.SparseCategoricalAccuracy({ "name": "right" })] }), /Metric "right" takes targets of .* for output 0, but metric "error" takes .*\. The metrics of one output take the same targets/);
    // The dataset gives a target for each measured output, and for those alone.
    const model = await gw.model.create(twoNetworks(undefined, { "metrics": [new M.MeanAbsoluteError({ "output": 1 })] }));
    await assert.rejects(model.fit(samples(), { "epochs": 1 }), /The model has 2 input\(s\) and takes 1 target\(s\), one for each output that a metric measures, but a sample has 2 "x" and 0 "y" tensor\(s\)/);
    await assert.rejects(model.fit(samples({ "targets": (index) => [wantedOf(index), wantedOf(index)] }), { "epochs": 1 }), /takes 1 target\(s\).* 2 "y" tensor\(s\)/);
    await assert.rejects(model.fit(samples({ "targets": () => [[1, 2, 3]] }), { "epochs": 1 }), /The target for model output 1 \("y"\) expects/);
    await model.dispose();
});
