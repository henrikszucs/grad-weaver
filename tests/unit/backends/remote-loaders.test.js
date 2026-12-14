// Named loaders (step 9 of the distribution plan, src/model/remote/rows.js): where the instance
// that offers a resource offers the dataset's `remoteLoader`, a sample's definition travels as JSON
// and that loader makes it there, not its values; it keeps them as samples sent, and a sample whose
// definition is not JSON, or a loader it lacks, is sent as before.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { decodeMessage } from "../../../src/backend/remote/messages.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";

const L = gw.layers;

// A sample of a definition { index }: 50 values and a target.
const load = async ({ index }) => ({
    "x": new gw.data.Tensor(Float32Array.from({ "length": 50 }, (_, at) => Math.sin(index * 0.3 + at)), [50]),
    "y": new gw.data.Tensor([Math.cos(index)], [1])
});

// A resource offered with `offer`, its "remote" resource, the rows of samples each run sent and
// the definitions each run named: { remote, sent, remove() }.
async function offered(offer = {}) {
    const { ends } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const sent = { "rows": 0, "loaded": 0 };
    const send = ends[0].send;
    ends[0].send = (bytes) => {
        const { header, tensors } = decodeMessage(bytes.slice());
        tensors.forEach((tensor) => tensor.dispose());
        // A run that names no rows sends its whole batch.
        if (header.type === "run" && header.step === "train") {
            sent.rows += header.rows ? header.rows.sent.filter(Boolean).length : header.batch;
            sent.loaded += (header.rows?.load ?? []).filter((each) => each !== null).length;
        }
        return send(bytes);
    };
    const local = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [local], ...offer });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": local } });
    return { remote, sent, "remove": async () => {
        await gw.backend.removeResource(remote);
        await gw.backend.removeResource(local);
    } };
}

async function trainedOn(remote, options, definitions = Array.from({ "length": 32 }, (_, index) => ({ index }))) {
    const input = new L.Input({ "shape": [50] });
    const model = await gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "units": 1, "name": "out", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 9 }) }).connect(input)],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [remote]
    });
    const loader = async (definition) => load(definition.index === undefined ? { "index": definition[0] } : definition);
    const dataset = new gw.data.Dataset(loader, { "batch": 8, ...options });
    dataset.add(...definitions);
    await model.fit(dataset, { "epochs": 2 });
    const weights = await model.getWeights();
    const values = [...await weights["out/kernel"].data()];
    Object.values(weights).forEach((tensor) => tensor.dispose());
    await model.dispose();
    return values;
}

test("the other instance loads samples by their definitions with the loader it offers, and the training is the same", async () => {
    const plain = await offered();
    const expected = await trainedOn(plain.remote, {});
    await plain.remove();

    let calls = 0;
    const loading = await offered({ "loaders": { "waves": async (definition) => (calls++, load(definition)) } });
    assert.deepEqual(await trainedOn(loading.remote, { "remoteLoader": "waves" }), expected, "bit for bit");
    assert.deepEqual(loading.sent, { "rows": 0, "loaded": 64 }, "every sample loaded there, every epoch");
    assert.equal(calls, 64);
    await loading.remove();

    // With a budget there, each is loaded once and kept.
    calls = 0;
    const keeping = await offered({ "loaders": { "waves": async (definition) => (calls++, load(definition)) } });
    assert.deepEqual(await trainedOn(keeping.remote, { "remoteLoader": "waves", "cacheMemory": { "remote": "1MB" } }), expected);
    assert.equal(calls, 32);
    await keeping.remove();
});

test("a loader the other instance lacks, or a definition that is not JSON, is sent as values; loaders are checked", async () => {
    const other = await offered({ "loaders": { "waves": load } });
    await trainedOn(other.remote, { "remoteLoader": "photos" });
    assert.deepEqual(other.sent, { "rows": 64, "loaded": 0 });
    other.sent.rows = 0;
    // A typed array is not JSON: its definition would not come back as it was.
    await trainedOn(other.remote, { "remoteLoader": "waves" }, Array.from({ "length": 32 }, (_, index) => Float32Array.of(index)));
    assert.deepEqual(other.sent, { "rows": 64, "loaded": 0 });
    await other.remove();

    const wrong = await offered({ "loaders": { "waves": async () => ({ "x": new gw.data.Tensor(new Float32Array(3), [3]), "y": new gw.data.Tensor([0], [1]) }) } });
    await assert.rejects(trainedOn(wrong.remote, { "remoteLoader": "waves" }), /has 3 values for input "[^"]+", where the model takes 50/);
    await wrong.remove();
    const spare = await gw.backend.addResource({ "backend": CPU.name });
    assert.throws(() => gw.backend.offerResources(new gw.backend.Channel({ "send": () => {} }), { "resources": [spare], "loaders": { "waves": "not a function" } }), /"loaders" of offerResources\(\) are loader functions by name/);
    assert.throws(() => new gw.data.Dataset(load, { "remoteLoader": 5 }), /"remoteLoader" must be the name of a loader/);
    await gw.backend.removeResource(spare);
});
