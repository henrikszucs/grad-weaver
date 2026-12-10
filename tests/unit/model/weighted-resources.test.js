// Losses with weights on several resources: a share of a batch divides by the weights of the whole
// batch (the divisors step, src/model/build/split.js), so that training, evaluation and the reported
// losses are one resource's, up to the order of additions, however uneven the weights of the shares
// are; in sections bit for bit; and on another instance's resource.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose, CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { weightedDataset, weightedModel, weightedSamples } from "../../helpers/weighted-models.js";

// Weights that differ much between the shares: the first samples of each batch of 8 weigh nothing.
const samples = weightedSamples(22).map((sample, index) => ({ ...sample, "weight": index % 8 < 3 ? 0 : (index % 8) ** 2 / 4 }));
const OPTIONS = {
    "weights": { "sampleWeights": true, "loss": { "classWeights": [1, 5, 0.25] } },
    "samples": { "sampleWeights": true, "loss": { "classWeights": [1, 5, 0.25], "divideBy": "samples" }, "divideBy": "samples" },
    "one of each": { "sampleWeights": true, "divideBy": "samples" },
    "classes only": { "loss": { "classWeights": [1, 5, 0.25] } }
};

// What a model logs while it trains (each batch's losses too), then evaluates to.
async function trainOn(resources, options, distribution) {
    const model = await gw.model.create(weightedModel({ ...options, resources, ...(distribution ? { distribution } : {}) }));
    const given = options.sampleWeights ? samples : samples.map(({ x, y }) => ({ x, y }));
    const dataset = weightedDataset(given, { "batch": 8 });
    const values = [];
    const logs = await model.fit(dataset, { "epochs": 3, "validationData": dataset, "callbacks": { "onBatchEnd": (_, { losses }) => values.push(...losses) } });
    values.push(...logs.flatMap(({ losses }) => [...losses.train, ...losses.val]), ...(await model.evaluate(dataset)).losses);
    await model.dispose();
    return values;
}

// Runs `use` with `count` CPU resources.
async function withResources(count, use) {
    const resources = [];
    try {
        for (let index = 0; index < count; index++) {
            resources.push(await gw.backend.addResource({ "backend": CPU.name }));
        }
        await use(resources);
    } finally {
        await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
    }
}

test("two and three resources train on weighted samples as one does", () => withResources(3, async (resources) => {
    const before = gw.memory().tensors;
    for (const [label, options] of Object.entries(OPTIONS)) {
        const one = await trainOn(resources.slice(0, 1), options);
        assert.ok(one.every(Number.isFinite), label);
        assertClose(await trainOn(resources.slice(0, 2), options), one, 2e-5);
        assertClose(await trainOn(resources, options), one, 2e-5);
        // Shares of given sizes, and a batch of an evaluation whole on one resource.
        assertClose(await trainOn(resources, options, { "mode": "replicas", "shares": [1, 3, 0] }), one, 2e-5);
        assertClose(await trainOn(resources.slice(0, 2), options, { "mode": "replicas", "shares": [1, 0] }), one, 2e-5);
    }
    assert.equal(gw.memory().tensors, before);
}));

test("a model in sections trains on weighted samples bit for bit as on one resource", () => withResources(2, async ([first, second]) => {
    for (const [label, options] of Object.entries(OPTIONS)) {
        const one = await trainOn([first], options);
        for (const layers of [{ "hidden": first, "scores": second, "numbers": second }, { "hidden": first, "scores": first, "numbers": second }]) {
            assert.deepEqual(await trainOn([first, second], options, { "mode": "sections", layers }), one, label);
        }
    }
}));

test("another instance's resource takes a weighted share, and can be the primary", () => withResources(1, async ([local]) => {
    const { id, steps, remove } = await machine();
    try {
        const one = await trainOn([local], OPTIONS.weights);
        assertClose(await trainOn([local, id], OPTIONS.weights), one, 2e-5);
        assert.equal(steps.divisors, undefined);
        assertClose(await trainOn([id, local], OPTIONS.weights), one, 2e-5);
        assert.equal(steps.divisors, 9);
        assert.deepEqual(await trainOn([id], OPTIONS.weights), one);
    } finally {
        await remove();
    }
}));
