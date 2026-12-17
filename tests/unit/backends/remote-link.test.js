// The test link of tests/helpers/links.js, a network of a set bandwidth and latency in this process,
// which tests/bench/distributed/distributed.mjs measures the cost formula of distribution on: a message takes
// its bytes / bandwidth to send and arrives `latency` later, messages queue behind each other and
// keep their order, and a model on a local and a remote resource over a slow link trains to the
// same weights as over no delay at all.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { direction, linkedChannels } from "../../helpers/links.js";
import { CPU } from "../../helpers/helpers.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

test("a message arrives its bytes / bandwidth and the latency after it is sent, behind those before it", async () => {
    const network = { "bandwidth": 1e6, "latency": 0.004 };
    const start = performance.now();
    const arrived = [];
    await new Promise((resolve) => {
        const send = direction((bytes) => {
            arrived.push({ "size": bytes.length, "ms": performance.now() - start });
            if (arrived.length === 3) {
                resolve();
            }
        }, network);
        // 10 ms of sending, then 2 ms behind it, and one that is all latency behind both.
        send(new Uint8Array(10000));
        send(new Uint8Array(2000));
        send(new Uint8Array(1));
        assert.deepEqual(send.counted, { "bytes": 12001, "messages": 3 });
    });
    assert.deepEqual(arrived.map(({ size }) => size), [10000, 2000, 1], "in order");
    // Never before its time (the second's waits for the first's bytes); later only by what a busy
    // thread adds, since the tests run side by side.
    const expected = [14, 16, 16];
    arrived.forEach(({ ms }, index) => {
        assert.ok(ms >= expected[index] - 0.5 && ms < expected[index] + 250, `message ${index} after ${ms.toFixed(2)} ms, not about ${expected[index]}`);
    });
});

test("a model on a local and a remote resource trains to the same weights over a slow link as over none", async () => {
    const weights = [];
    for (const network of [{ "bandwidth": Infinity, "latency": 0 }, { "bandwidth": 2e6, "latency": 0.003 }]) {
        const { ends, counted } = linkedChannels(gw, network);
        const offered = await gw.backend.addResource({ "backend": CPU.name });
        gw.backend.offerResources(ends[1], { "resources": [offered] });
        const local = await gw.backend.addResource({ "backend": CPU.name });
        const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
        const input = new gw.layers.Input({ "shape": [8] });
        const hidden = new gw.layers.Dense({ "units": 6, "activation": "tanh", "name": "hidden", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 3 }) }).connect(input);
        const model = await gw.model.create({
            "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2, "name": "out", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 4 }) }).connect(hidden)],
            "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [local, remote]
        });
        await model.fit(arrayDataset(waveSamples(32), { "batch": 8 }), { "epochs": 2 });
        const tensors = await model.getWeights();
        weights.push(Object.fromEntries(await Promise.all(Object.entries(tensors).map(async ([name, tensor]) => [name, [...await tensor.data()]]))));
        Object.values(tensors).forEach((tensor) => tensor.dispose());
        assert.ok(counted[0].messages > 8 && counted[1].bytes > 0, "the steps went over the link");
        await model.dispose();
        for (const id of [remote, local, offered]) {
            await gw.backend.removeResource(id);
        }
    }
    assert.deepEqual(weights[1], weights[0]);
});
