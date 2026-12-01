// Remote peers: a model trains on another GradWeaver instance's resource ("remote"), which that
// instance offers over a channel (gw.backend.offerResources). Over a loopback channel in this
// process, and with a second instance in a worker thread (remote-peer-worker.js), whose "js"
// resource computes as the local one does, so results are bit for bit those of local resources.
// Also what fails: a peer that lacks an op the model uses, a resource it does not offer, another
// protocol, a closed connection, messages that are not messages; and the channels themselves.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import gw from "../src/index.js";
import { encodeMessage } from "../src/backend/remote/messages.js";

const { Channel } = gw.backend;

const samples = Array.from({ "length": 64 }, (_, i) => ({ "x": Array.from({ "length": 8 }, (__, k) => Math.sin(i * 0.7 + k)), "y": [Math.cos(i * 0.3), Math.sin(i * 0.2)] }));

function datasetOf() {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) }), { "batch": 16 });
    dataset.add(...samples);
    return dataset;
}

function layersOf(apply = null) {
    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const normed = new gw.layers.BatchNormalization({ "name": "normalized" }).connect(hidden);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(apply ? apply.connect(normed) : normed);
    return { input, output };
}

async function modelOn(resources, { apply = null, compile } = {}) {
    const { input, output } = layersOf(apply);
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, compile, "metrics": [new gw.metrics.MeanAbsoluteError()],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

// Trains and evaluates a model on `resources`, and predicts: everything it gives, as data.
async function trainOn(resources) {
    const model = await modelOn(resources);
    const logs = await model.fit(datasetOf(), { "epochs": 2 });
    const evaluation = await model.evaluate(datasetOf());
    using probe = new gw.data.Tensor(samples.slice(0, 3).flatMap((sample) => sample.x), [3, 8]);
    const predicted = await model.predict(probe);
    const predictions = Array.from(await predicted.data());
    predicted.dispose();
    await model.dispose();
    return { "losses": logs.map((log) => log.losses.train), "metrics": logs.map((log) => log.metrics.train), evaluation, predictions };
}

// Two channels in this process, each delivering to the other on the next turn.
function loopback() {
    const ends = [];
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    return ends;
}

// A peer in a worker thread, and a resource of it here. end() ends the worker.
async function workerPeer() {
    const worker = new Worker(new URL("./remote-peer-worker.js", import.meta.url));
    const channel = gw.backend.createChannel(worker);
    const resource = await gw.backend.addResource({ "backend": "remote", "options": { channel, "resource": "worker-cpu" } });
    return { resource, "end": () => worker.terminate() };
}

test("a model on another instance's resource trains, evaluates and predicts as on a local one, bit for bit", async () => {
    const [mine, theirs] = loopback();
    const offered = await gw.backend.addResource({ "backend": "js" });
    gw.backend.offerResources(theirs, { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": mine, "resource": offered } });
    const info = gw.backend.listResources().find((resource) => resource.id === remote);
    assert.equal(info.backend, "remote");
    assert.equal(info.threads, 1);
    assert.deepEqual(await trainOn([remote]), await trainOn([offered]));
    // A local primary and the remote resource: as two local ones.
    const local = await gw.backend.addResource({ "backend": "js" });
    assert.deepEqual(await trainOn([local, remote]), await trainOn([local, offered]));
    for (const resource of [remote, offered, local]) {
        await gw.backend.removeResource(resource);
    }
});

test("a second instance in a worker thread trains a model, which saves and loads as any other", async () => {
    const peer = await workerPeer();
    const local = await gw.backend.addResource({ "backend": "js" });
    try {
        assert.deepEqual(await trainOn([peer.resource]), await trainOn([local]));
        // Saving reads the weights from the other instance.
        const model = await modelOn([peer.resource]);
        await model.fit(datasetOf(), { "epochs": 1 });
        const chunks = [];
        await model.export((chunk) => chunks.push(chunk), { "optimizer": true });
        const loaded = await gw.model.load(new Uint8Array(Buffer.concat(chunks)), { "resources": [local] });
        using probe = new gw.data.Tensor(samples[0].x, [1, 8]);
        const [here, there] = await Promise.all([loaded.predict(probe), model.predict(probe)]);
        assert.deepEqual(await here.data(), await there.data());
        here.dispose();
        there.dispose();
        await loaded.dispose();
        await model.dispose();
    } finally {
        await peer.end();
        await gw.backend.removeResource(local);
    }
});

test("a peer that lacks an op of the model, or a resource, or that speaks another protocol, is refused with what is missing", async () => {
    gw.ops.define({ "name": "halved", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "decompose": (ops, [x]) => ops.mul(x, 0.5) });
    class Halve extends gw.layers.Layer {
        call([x], ops) {
            return ops.halved(x);
        }
    }
    const peer = await workerPeer();
    // The channel does not end its worker: that is the application's decision.
    const other = new Worker(new URL("./remote-peer-worker.js", import.meta.url));
    try {
        await assert.rejects(modelOn([peer.resource], { "apply": new Halve() }), /lacks ops this model uses: halved \(version 1\)/);
        // The steps compile there: a kernel forced by a name the other instance does not have.
        await assert.rejects(modelOn([peer.resource], { "compile": { "kernels": { "matmul": "js.matmul.nowhere" } } }), gw.errors.CompileError);
        // The other instance compiles with its own resources; a fallback names one of this one's.
        await assert.rejects(modelOn([peer.resource], { "compile": { "fallback": "resource:anything" } }), /compile\.fallback on another instance's resource \("[^"]+"\) is not implemented yet/);
        await assert.rejects(gw.backend.addResource({ "backend": "remote", "options": { "channel": gw.backend.createChannel(other), "resource": "gpu0" } }), /offers no resource "gpu0" on this channel\. It offers: "worker-cpu"/);
    } finally {
        await peer.end();
        await other.terminate();
        await gw.backend.removeResource(peer.resource);
    }
    // A peer of another protocol: an answer to the handshake made by hand.
    const channel = new Channel({
        "send": async (bytes) => {
            const id = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true)))).id;
            const answer = await encodeMessage({ "type": "welcome", "re": id, "protocol": 99, "library": "9.9.9", "ops": [], "resources": [] });
            setImmediate(() => channel.receive(answer));
        }
    });
    await assert.rejects(gw.backend.addResource({ "backend": "remote", "options": { channel, "resource": "x" } }), /speaks protocol 99/);
    await assert.rejects(gw.backend.addResource({ "backend": "remote", "options": { "resource": "x" } }), /needs \{ options: \{ channel, resource \} \}/);
});

test("a connection that ends during training stops fit() with a ResourceLostError; once the resource is removed, training goes on", async () => {
    const peer = await workerPeer();
    let second = null;
    const local = await gw.backend.addResource({ "backend": "js" });
    try {
        const model = await modelOn([local, peer.resource]);
        const lost = (error) => error instanceof gw.errors.ResourceLostError && error.resource === peer.resource && /the worker exited/.test(error.message);
        await assert.rejects(model.fit(datasetOf(), { "epochs": 3, "callbacks": { "onEpochEnd": () => peer.end() } }), lost);
        // Until the application removes it, every call fails.
        await assert.rejects(model.evaluate(datasetOf()), lost);
        await gw.backend.removeResource(peer.resource);
        const logs = await model.fit(datasetOf(), { "epochs": 1 });
        assert.ok(Number.isFinite(logs[0].losses.train[0]));
        await model.dispose();

        // A model whose primary was on the other instance has lost its weights.
        second = await workerPeer();
        const stranded = await modelOn([second.resource, local]);
        await second.end();
        await gw.backend.removeResource(second.resource);
        await assert.rejects(model.evaluate(datasetOf()), /disposed/);
        await assert.rejects(stranded.evaluate(datasetOf()), (error) => error instanceof gw.errors.ResourceLostError && error.resource === second.resource);
        await stranded.dispose();
    } finally {
        // A worker left running would keep the test process alive.
        await peer.end();
        await second?.end();
        await gw.backend.removeResource(local);
    }
});

test("channels: one message after the other, messages held until a WebSocket opens, and what is not a message ends one", async () => {
    // send() returns a Promise: the next message waits for it.
    const sent = [];
    let release;
    const slow = new Channel({ "send": (bytes) => new Promise((resolve) => {
        sent.push(bytes[0]);
        release = resolve;
    }) });
    const { TRANSMIT } = await import("../src/backend/remote/channel.js");
    slow[TRANSMIT](new Uint8Array([1]));
    slow[TRANSMIT](new Uint8Array([2]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(sent, [1]);
    release();
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(sent, [1, 2]);

    // A WebSocket that is still opening: messages wait for "open"; one that arrives is received.
    const listeners = {};
    const socket = {
        "readyState": 0, "binaryType": "blob", "sent": [], "closes": 0,
        "addEventListener": (type, listener) => {
            listeners[type] = listener;
        },
        "send": (bytes) => socket.sent.push(bytes),
        "close": () => {
            socket.closes++;
        }
    };
    const channel = gw.backend.createChannel(socket);
    assert.equal(socket.binaryType, "arraybuffer");
    channel[TRANSMIT](new Uint8Array([7]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(socket.sent.length, 0);
    socket.readyState = 1;
    listeners.open({});
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(socket.sent.map((bytes) => bytes[0]), [7]);
    const closed = [];
    channel.onClose = (reason) => closed.push(reason);
    // The socket closed: the channel ends, and does not close the socket again.
    listeners.close({});
    assert.equal(channel.closed, true);
    assert.deepEqual(closed, ["the WebSocket closed"]);
    assert.equal(socket.closes, 0);

    // Bytes that are not a message, sent to a peer: its channel reports them and ends, and asks
    // the application to close its connection.
    const errors = [];
    let ended = 0;
    const offered = new Channel({ "send": () => {}, "close": () => ended++, "onError": (error) => errors.push(error.message) });
    const resource = await gw.backend.addResource({ "backend": "js" });
    gw.backend.offerResources(offered, { "resources": [resource] });
    offered.receive(new Uint8Array([200, 0, 0, 0, 1, 2]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(offered.closed, true);
    assert.equal(ended, 1);
    assert.match(errors[0], /shorter than its header says/);
    assert.throws(() => gw.backend.offerResources(new Channel({ "send": () => {} }), { "resources": [] }), /needs \{ resources \}/);
    assert.throws(() => new Channel({}), /needs \{ send\(bytes\) \}/);
    assert.throws(() => gw.backend.createChannel({}), /needs a WebSocket, a Worker or a MessagePort/);
    await gw.backend.removeResource(resource);
});
