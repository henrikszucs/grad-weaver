// Microbatches of a model in sections (step 15 of the distribution plan, src/model/distribution/
// sections/microbatches.js): a batch is trained in parts whose stages the sections take as they
// come; the update runs once, from the parts' gradients averaged. The same training as on one
// resource but for the order of additions; and, on simulated machines that take time per sample,
// two sections train faster than one machine that does all the work.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { machine, machineClock } from "../../helpers/machines.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

const L = gw.layers;
const NAMES = ["first", "second", "third", "out"];

function chain(resources, distribution) {
    const input = new L.Input({ "name": "in", "shape": [8] });
    let last = input;
    NAMES.forEach((name, index) => {
        last = new L.Dense({ name, "units": name === "out" ? 2 : 16, "activation": name === "out" ? null : "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": index + 1 }) }).connect(last);
    });
    return gw.model.create({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError({ "name": "loss" })], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), resources, distribution });
}

const halves = (resources) => Object.fromEntries(NAMES.map((name, index) => [name, resources[index < 2 ? 0 : 1]]));

// Predictions and the evaluation's loss after training: with parts, each in parts too.
async function predictionsAfter(model) {
    await model.fit(arrayDataset(waveSamples(64), { "batch": 16 }), { "epochs": 3 });
    const probe = new gw.data.Tensor(waveSamples(5).flatMap((sample) => sample.x), [5, 8]);
    const predicted = await model.predict(probe);
    const values = [...await predicted.data()];
    [probe, predicted].forEach((tensor) => tensor.dispose());
    const { losses } = await model.evaluate(arrayDataset(waveSamples(64), { "batch": 16 }));
    return [...values, ...losses];
}

test("in parts, two sections train, evaluate and predict as one resource does but for the order of additions", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" })];
    const whole = await chain([ids[0]]);
    const expected = await predictionsAfter(whole);
    await whole.dispose();
    for (const microbatches of [2, 4, "auto"]) {
        const model = await chain(ids, { "mode": "sections", "layers": halves(ids), microbatches });
        const actual = await predictionsAfter(model);
        actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-4, `${microbatches} parts: ${value} against ${expected[index]}`));
        await model.dispose();
    }
    await assert.rejects(chain(ids, { "mode": "sections", "microbatches": 0 }), /"distribution.microbatches" must be a whole number above 0, or "auto"/);
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});

test("two sections in parts train at least 1.5 times as fast as one machine that does all the work", async () => {
    // By the machines' clock (machineClock()): each run takes what the test gave its machine, and
    // two count once only where both machines had them at once, whatever else the computer does.
    // (By the real one, a busy thread made two sections look slower than one machine.)
    const clock = machineClock();
    const seconds = async (resources, distribution) => {
        const model = await chain(resources, distribution);
        const data = arrayDataset(waveSamples(64), { "batch": 32 });
        await model.fit(data, { "epochs": 1 });
        const start = performance.now();
        await model.fit(data, { "epochs": 1 });
        const took = performance.now() - start;
        await model.dispose();
        return took;
    };
    // A machine charges each run its time per sample (test machines hold answers by timers, coarse
    // on Windows, so the times are tens of milliseconds). The single machine runs the whole model in
    // one run: 40 ms a sample. Of two sections, the first runs two stages a part (the forward and the
    // backward pass of its half), a quarter of that work each, the last one stage of half.
    const one = await machine({ "each": 0.04 });
    const halvesOf = [await machine({ "each": 0.01 }), await machine({ "each": 0.02 })];
    const ids = halvesOf.map((each) => each.id);
    let alone;
    let inParts;
    try {
        alone = await seconds([one.id]);
        inParts = await seconds(ids, { "mode": "sections", "layers": halves(ids), "microbatches": 8 });
    } finally {
        clock.restore();
    }
    assert.ok(alone / inParts >= 1.5, `one machine ${alone.toFixed(0)} ms an epoch, two sections in parts ${inParts.toFixed(0)} ms`);
    await Promise.all([one, ...halvesOf].map((each) => each.remove()));
});
