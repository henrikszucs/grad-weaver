// distribution: "auto" (step 16 of the distribution plan, src/model/distribution/auto.js):
// model.create() estimates a step on one resource, as replicas and in sections, and takes the
// fastest that fits: one CPU beside another instance behind a slow link trains alone; two other
// instances behind fast links share the work; resources that each lack room for the model take a
// section each. model.distribution() gives the estimates.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const L = gw.layers;

function model(resources, units = 32, depth = 2) {
    const input = new L.Input({ "shape": [8] });
    let hidden = input;
    for (let layer = 0; layer < depth; layer++) {
        hidden = new L.Dense({ units, "activation": "tanh" }).connect(hidden);
    }
    return gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 2 }).connect(hidden)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), resources, "distribution": "auto" });
}

async function trains(trained) {
    await trained.fit(arrayDataset(waveSamples(32), { "batch": 8 }), { "epochs": 1 });
}

test("a CPU beside another instance behind a slow link trains alone; the estimates say why", async () => {
    const local = await gw.backend.addResource({ "backend": CPU.name });
    const far = await machine({ "network": { "bandwidth": 8e6, "latency": 0.02 } });
    const trained = await model([far.id, local]);
    const { mode, resources, estimates } = trained.distribution();
    assert.equal(mode, "single");
    assert.deepEqual(resources.map(({ resource }) => resource), [local]);
    assert.ok(estimates.single < estimates.replicas && estimates.sections === Infinity, JSON.stringify(estimates));
    await trains(trained);
    await trained.dispose();
    await far.remove();
    await gw.backend.removeResource(local);
});

test("two other instances behind fast links share the work as replicas", async () => {
    // 512 units: the work grows with the batch times the weights, the exchange with the weights.
    // Machines that measure ten times slower than a CPU here: the exchange then costs less than
    // half the work.
    const machines = [await machine({ "madds": 1e-8 }), await machine({ "madds": 1e-8 })];
    const trained = await model(machines.map((each) => each.id), 512);
    const { mode, resources, estimates } = trained.distribution();
    assert.equal(mode, "replicas", JSON.stringify(estimates));
    assert.equal(resources.length, 2);
    assert.ok(estimates.replicas < estimates.single, JSON.stringify(estimates));
    await trains(trained);
    await trained.dispose();
    await Promise.all(machines.map((each) => each.remove()));
});

test("resources that each lack room for the model take a section each; none with room at all is refused", async () => {
    // Four layers of 256 x 256 weights, a quarter of a MB each, which training takes about three times
    // over with Adam's moments and its plans (2.3 MB of variables; the updates are made in place
    // where the device holds them): more than a resource has, while a section of them fits.
    const ids = [await gw.backend.addResource({ "backend": CPU.name, "memory": "3MB" }), await gw.backend.addResource({ "backend": CPU.name, "memory": "3MB" })];
    const trained = await model(ids, 256, 4);
    const { mode, resources, estimates } = trained.distribution();
    assert.equal(mode, "sections", JSON.stringify(estimates));
    assert.equal(resources.length, 2);
    // Sections chosen for want of room do not split the training step into parts, which would
    // keep every gradient beside the weights: on "wasm" they did not fit then.
    assert.deepEqual(resources.map((each) => each.microbatches), [1, 1]);
    await trains(trained);
    await trained.dispose();
    const small = await gw.backend.addResource({ "backend": CPU.name, "memory": "100KB" });
    await assert.rejects(model([small], 256), /distribution "auto": the model needs about \d+ MB to train, which none of its resources has/);
    for (const id of [...ids, small]) {
        await gw.backend.removeResource(id);
    }
});

test("an imported model is distributed by \"auto\" too, built again where replicas split its training step", async () => {
    const local = await gw.backend.addResource({ "backend": CPU.name });
    const source = await model([local], 512);
    const file = await exportBytes(source, { "optimizer": true });
    const expected = await source.getWeights();
    await source.dispose();
    const machines = [await machine({ "madds": 1e-8 }), await machine({ "madds": 1e-8 })];
    const imported = await gw.model.import(file, { "resources": machines.map((each) => each.id), "distribution": "auto" });
    assert.equal(imported.distribution().mode, "replicas");
    const weights = await imported.getWeights();
    for (const [name, tensor] of Object.entries(expected)) {
        assert.deepEqual([...await weights[name].data()], [...await tensor.data()], `${name} as the file holds it`);
    }
    [...Object.values(expected), ...Object.values(weights)].forEach((tensor) => tensor.dispose());
    await trains(imported);
    await imported.dispose();
    await Promise.all(machines.map((each) => each.remove()));
    await gw.backend.removeResource(local);
});
