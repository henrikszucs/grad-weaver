// Samples that stay on another instance (step 7 of the distribution plan, src/model/remote/rows.js):
// with `cacheMemory.remote`, a sample travels to another instance once, and is named by its number
// after that, while the budget lasts; a replica there gets first the samples it holds. Counted from
// the messages themselves: the rows each run sends.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { decodeMessage } from "../../../src/backend/remote/messages.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";

const L = gw.layers;
const WIDTH = 500;

// A resource of this process offered over a channel (`offer`: offerResources' other options), its
// "remote" resource, and the rows of samples each run sent so far: { remote, sent, remove() }.
async function offered(offer = {}) {
    const { ends } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const sent = { "rows": 0 };
    const send = ends[0].send;
    ends[0].send = (bytes) => {
        const { header, tensors } = decodeMessage(bytes.slice());
        tensors.forEach((tensor) => tensor.dispose());
        if (header.type === "run" && header.feeds.length > 0 && header.step !== "update" && header.step !== "divisors") {
            sent.rows += header.rows ? header.rows.sent.filter(Boolean).length : header.batch;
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

function model(resources) {
    const input = new L.Input({ "shape": [WIDTH] });
    return gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "units": 1, "name": "out", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 5 }) }).connect(input)],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), resources
    });
}

// 128 samples of WIDTH values (2 KB each), shuffled every epoch.
function samples(cacheMemory) {
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Float32Array.from({ "length": WIDTH }, (_, at) => Math.sin(index * 0.1 + at)), [WIDTH]),
        "y": new gw.data.Tensor([Math.cos(index)], [1])
    }), { "batch": 32, "shuffle": true, cacheMemory });
    dataset.add(...Array.from({ "length": 128 }, (_, index) => index));
    return dataset;
}

const weightsOf = async (trained) => {
    const tensors = await trained.getWeights();
    const values = [...await tensors["out/kernel"].data()];
    Object.values(tensors).forEach((tensor) => tensor.dispose());
    return values;
};

test("a model on another instance alone sends each sample once while the budget lasts, and trains as without it", async () => {
    const results = [];
    for (const cacheMemory of [0, { "remote": "1MB" }, { "remote": 70 * 2004 }]) {
        const other = await offered();
        const trained = await model([other.remote]);
        const data = samples(cacheMemory);
        const perEpoch = [];
        for (let epoch = 0; epoch < 3; epoch++) {
            const before = other.sent.rows;
            await trained.fit(data, { "epochs": 1 });
            perEpoch.push(other.sent.rows - before);
        }
        results.push({ perEpoch, "weights": await weightsOf(trained) });
        await trained.dispose();
        await other.remove();
    }
    assert.deepEqual(results[0].perEpoch, [128, 128, 128], "without a budget every sample every epoch");
    assert.deepEqual(results[1].perEpoch, [128, 0, 0], "with room for all, each once");
    assert.equal(results[2].perEpoch[0], 128);
    assert.deepEqual(results[2].perEpoch.slice(1), [58, 58], "70 kept, the other 58 every epoch");
    assert.deepEqual(results[1].weights, results[0].weights, "the same training, bit for bit");
    assert.deepEqual(results[2].weights, results[0].weights);
});

test("on two resources, a replica on another instance gets first the samples it holds: little travels once it holds its part", async () => {
    const sent = [];
    for (const cacheMemory of [0, { "remote": 80 * 2004 }]) {
        const other = await offered();
        const local = await gw.backend.addResource({ "backend": CPU.name });
        const trained = await model([local, other.remote]);
        const data = samples(cacheMemory);
        await trained.fit(data, { "epochs": 4 });
        const before = other.sent.rows;
        await trained.fit(data, { "epochs": 1 });
        sent.push(other.sent.rows - before);
        await trained.dispose();
        await other.remove();
        await gw.backend.removeResource(local);
    }
    assert.equal(sent[0], 64, "half of every batch, without a budget");
    assert.ok(sent[1] < 0.1 * sent[0], `${sent[1]} of ${sent[0]} rows sent in the fifth epoch`);
});

test("the offer's cacheMemory limits what samples take there, as the dataset's budget does", async () => {
    const other = await offered({ "cacheMemory": 30 * 2004 });
    const trained = await model([other.remote]);
    const data = samples({ "remote": "1MB" });
    await trained.fit(data, { "epochs": 1 });
    const before = other.sent.rows;
    await trained.fit(data, { "epochs": 1 });
    assert.equal(other.sent.rows - before, 98, "30 kept there");
    await trained.dispose();
    await other.remove();
    const spare = await gw.backend.addResource({ "backend": CPU.name });
    assert.throws(() => gw.backend.offerResources(new gw.backend.Channel({ "send": () => {} }), { "resources": [spare], "cacheMemory": { "gpu": 1 } }), /no option "gpu"/);
    await gw.backend.removeResource(spare);
});
