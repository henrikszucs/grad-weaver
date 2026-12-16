// Protocol 3 of the "remote" backend (src/backend/remote/, src/model/remote/peer.js): messages in
// parts over a transport that limits their size, the times every answer carries and the link
// measured from them (ResourceInfo.link), and a resource lost when a request outlasts its
// `timeout`.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { decodeMessage } from "../../../src/backend/remote/messages.js";
import { cutMessage } from "../../../src/backend/remote/parts.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

const L = gw.layers;

function dense(resources) {
    const input = new L.Input({ "shape": [8] });
    const hidden = new L.Dense({ "units": 32, "activation": "tanh", "name": "hidden", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 1 }) }).connect(input);
    return gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "units": 2, "name": "out", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 2 }) }).connect(hidden)],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), resources
    });
}

async function weightsOf(model) {
    const tensors = await model.getWeights();
    const values = Object.fromEntries(await Promise.all(Object.entries(tensors).map(async ([name, tensor]) => [name, [...await tensor.data()]])));
    Object.values(tensors).forEach((tensor) => tensor.dispose());
    return values;
}

// Two channels of this process, each message handed to the other end in a later task; each side's
// sends noted (their sizes) and `tap(bytes)` shown what reaches the training side.
function channelPair({ partSize = undefined, tap = () => {} } = {}) {
    const sizes = [[], []];
    const ends = [];
    [0, 1].forEach((side) => ends.push(new gw.backend.Channel({ partSize, "send": (bytes) => {
        sizes[side].push(bytes.length);
        const copy = bytes.slice();
        setImmediate(() => {
            if (side === 1) {
                tap(copy);
            }
            ends[1 - side].receive(copy);
        });
    } })));
    return { ends, sizes };
}

async function trainedOver(ends) {
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const model = await dense([remote]);
    await model.fit(arrayDataset(waveSamples(32), { "batch": 8 }), { "epochs": 2 });
    const weights = await weightsOf(model);
    await model.dispose();
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
    return weights;
}

test("a channel with a partSize sends longer messages in parts, which the other side puts together: the same training", async () => {
    const whole = await trainedOver(channelPair().ends);
    const { ends, sizes } = channelPair({ "partSize": 256 });
    assert.deepEqual(await trainedOver(ends), whole);
    assert.ok(Math.max(...sizes[0], ...sizes[1]) <= 256, "no message longer than partSize");
    assert.ok(sizes[0].length > 40, "the graph and the weights went in many parts");
    // createChannel() passes it on, and refuses what is not a size.
    const { port1, port2 } = new MessageChannel();
    assert.equal(gw.backend.createChannel(port1, { "partSize": 1024 }).partSize, 1024);
    assert.equal(gw.backend.createChannel(port2).partSize, Infinity);
    port1.close();
    for (const partSize of [10, 100.5, "1KB"]) {
        assert.throws(() => new gw.backend.Channel({ "send": () => {}, partSize }), /"partSize" must be a whole number of bytes, at least 64/);
    }
});

test("a part out of its place is a damaged message: the channel ends, and says why", () => {
    const errors = [];
    const reasons = [];
    const channel = new gw.backend.Channel({ "send": () => {}, "onError": (error) => errors.push(error.message), "onClose": (reason) => reasons.push(reason) });
    const parts = cutMessage(new Uint8Array(300), 100, 7);
    channel.receive(parts[0]);
    channel.receive(parts[2]);
    assert.match(errors[0], /part 2 of message 7, where part 1 of message 7 was due/);
    assert.equal(reasons.length, 1);
});

test("every answer says how long its request waited and was handled there, and ResourceInfo.link is measured from the rest", async () => {
    // Up to three links: a busy CPU (other test files beside this one) stretches the link's timers
    // (a latency of 36 ms measured once), which says nothing of the measuring.
    for (let attempt = 1; ; attempt++) {
        const link = await measuredLink();
        const close = link.latency >= 0.004 && link.latency < 0.012 && link.bytesPerSecond > 20e6 / 2.5 && link.bytesPerSecond < 20e6 * 1.5;
        if (close || attempt === 3) {
            assert.ok(link.latency >= 0.004 && link.latency < 0.012, `latency ${link.latency} s, not about 0.004`);
            assert.ok(link.bytesPerSecond > 20e6 / 2.5 && link.bytesPerSecond < 20e6 * 1.5, `${link.bytesPerSecond} bytes per second, not about 2e7`);
            break;
        }
    }
});

// A link of 4 ms and 20 MB/s, a model trained over it, and the link that ResourceInfo then gives.
async function measuredLink() {
    const network = { "bandwidth": 20e6, "latency": 0.004 };
    const { ends } = linkedChannels(gw, network);
    const headers = [];
    const receive = ends[0].receive.bind(ends[0]);
    ends[0].receive = (bytes) => {
        const { header, tensors } = decodeMessage(bytes);
        tensors.forEach((tensor) => tensor.dispose());
        headers.push(header);
        receive(bytes);
    };
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const infoOf = () => gw.backend.listResources().find((info) => info.id === remote);
    assert.equal(infoOf().link, undefined, "the handshake alone tells the latency, not the bandwidth");
    // Weights of 400 KB: the model's starting values and each update are large requests.
    const input = new L.Input({ "shape": [100] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 1000 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD(), "resources": [remote] });
    const samples = Array.from({ "length": 16 }, (_, index) => ({ "x": Array.from({ "length": 100 }, (__, at) => Math.sin(index + at)), "y": new Array(1000).fill(0.5) }));
    await model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 2 });
    const { link } = infoOf();
    assert.ok(headers.length > 3 && headers.every(({ waited, seconds }) => waited >= 0 && seconds >= 0), "times in every answer");
    await model.dispose();
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
    return link;
}

test("a request that outlasts the timeout loses the resource; a timeout that is not a number of seconds is refused", async () => {
    const slow = await machine({ "fixed": 0.4, "timeout": 0.1 });
    const model = await dense([slow.id]);
    await assert.rejects(model.fit(arrayDataset(waveSamples(16), { "batch": 8 }), { "epochs": 1 }), (error) => error instanceof gw.errors.ResourceLostError && /no answer within 0\.1 s/.test(error.message));
    await model.dispose();
    await slow.remove();
    // Within its timeout, a machine of the same speed trains.
    const patient = await machine({ "fixed": 0.02, "timeout": 5 });
    const trained = await dense([patient.id]);
    await trained.fit(arrayDataset(waveSamples(16), { "batch": 8 }), { "epochs": 1 });
    await trained.dispose();
    await patient.remove();
    // A channel nobody answers on: addResource() waits as long as the timeout says.
    const silent = new gw.backend.Channel({ "send": () => {} });
    await assert.rejects(gw.backend.addResource({ "backend": "remote", "options": { "channel": silent, "resource": "gpu0", "timeout": 0.05 } }), /gave no answer within 0\.05 s/);
    for (const timeout of [0, -1, "5s", Infinity]) {
        await assert.rejects(gw.backend.addResource({ "backend": "remote", "options": { "channel": silent, "resource": "gpu0", timeout } }), /"timeout" of a "remote" resource is a number of seconds above 0/);
    }
    silent.close();
});
