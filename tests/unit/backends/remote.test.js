// Remote peers: a model trains on another GradWeaver instance's resource ("remote"), which that
// instance offers over a channel (gw.backend.offerResources). Over a loopback channel in this
// process, and with a second instance in a worker thread (remote-peer-worker.js), whose CPU
// resource ("js", or "wasm" under npm run test:wasm) computes as the local one does, so results
// are bit for bit those of local resources. (A GPU offered this way is a case of cases/webgpu/.)
// Also what fails: a peer that lacks an op the model uses, a resource it does not offer, another
// protocol, a closed connection, messages that are not messages; and the channels themselves.

import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { test } from "node:test";
import { MessageChannel, Worker } from "node:worker_threads";
import gw from "../../../src/index.js";
import { decodeMessage, encodeMessage } from "../../../src/backend/remote/messages.js";
import { CPU } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Channel } = gw.backend;

const samples = waveSamples(64);
const datasetOf = () => arrayDataset(samples, { "batch": 16 });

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
async function trainOn(resources, compile) {
    const model = await modelOn(resources, { compile });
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
    const worker = new Worker(new URL("./remote-peer-worker.js", import.meta.url), { "workerData": { "backend": CPU.name } });
    const channel = gw.backend.createChannel(worker);
    const resource = await gw.backend.addResource({ "backend": "remote", "options": { channel, "resource": "worker-cpu" } });
    return { resource, "end": () => worker.terminate() };
}

test("a model on another instance's resource trains, evaluates and predicts as on a local one, bit for bit", async () => {
    const [mine, theirs] = loopback();
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(theirs, { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": mine, "resource": offered } });
    const info = gw.backend.listResources().find((resource) => resource.id === remote);
    assert.equal(info.backend, "remote");
    assert.equal(info.threads, 1);
    assert.deepEqual(await trainOn([remote]), await trainOn([offered]));
    // A local primary and the remote resource: as two local ones.
    const local = await gw.backend.addResource({ "backend": CPU.name });
    assert.deepEqual(await trainOn([local, remote]), await trainOn([local, offered]));
    // With a fallback, which names a resource of this instance: the other one falls back to its
    // CPU where its backend has no kernel (a CPU backend has one for every op).
    assert.deepEqual(await trainOn([remote], { "fallback": `resource:${local}` }), await trainOn([offered]));
    for (const resource of [remote, offered, local]) {
        await gw.backend.removeResource(resource);
    }
});

test("a second instance in a worker thread trains a model, which saves and loads as any other", async () => {
    const peer = await workerPeer();
    const local = await gw.backend.addResource({ "backend": CPU.name });
    try {
        assert.deepEqual(await trainOn([peer.resource]), await trainOn([local]));
        // Saving reads the weights from the other instance.
        const model = await modelOn([peer.resource]);
        await model.fit(datasetOf(), { "epochs": 1 });
        const loaded = await gw.model.import(await exportBytes(model, { "optimizer": true }), { "resources": [local] });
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
        // A fallback names a resource of this instance (the other instance then falls back to its
        // CPU), and not another instance's.
        await assert.rejects(modelOn([peer.resource], { "compile": { "fallback": "resource:anything" } }), /Unknown resource "anything"/);
        await assert.rejects(modelOn([peer.resource], { "compile": { "fallback": `resource:${peer.resource}` } }), (error) => error instanceof TypeError && /is another instance's \("remote"\)/.test(error.message));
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
    const local = await gw.backend.addResource({ "backend": CPU.name });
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
    const { TRANSMIT } = await import("../../../src/backend/remote/channel.js");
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
    const resource = await gw.backend.addResource({ "backend": CPU.name });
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

test("a remote resource is refused on a channel that has closed, also one that shook hands before", async () => {
    const [mine, theirs] = loopback();
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(theirs, { "resources": [offered] });
    const options = { "channel": mine, "resource": offered };
    const remote = await gw.backend.addResource({ "backend": "remote", options });
    mine.close("the application closed it");
    // The answer to the first handshake is no answer for a connection that has ended since.
    const count = gw.backend.listResources().length;
    await assert.rejects(gw.backend.addResource({ "backend": "remote", options }), /cannot be used: the connection closed: the application closed it/);
    assert.equal(gw.backend.listResources().length, count);
    const [unused] = loopback();
    unused.close();
    await assert.rejects(gw.backend.addResource({ "backend": "remote", "options": { "channel": unused, "resource": offered } }), /cannot be used: the connection closed: closed before it was used/);
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
});

test("a channel over a worker or a port stops listening to it once it has ended", () => {
    const events = ["message", "close", "exit", "error"];
    // A port of worker_threads: one that is listened to keeps its process alive.
    const { port1, port2 } = new MessageChannel();
    for (let round = 0; round < 2; round++) {
        const channel = gw.backend.createChannel(port1);
        assert.equal(port1.listenerCount("message"), 1);
        channel.close("done");
    }
    assert.deepEqual(events.map((type) => port1.listenerCount(type)), [0, 0, 0, 0]);
    port1.close();
    port2.close();
    // A worker: an error it throws after its channel ended is the application's to hear again.
    const worker = Object.assign(new EventEmitter(), { "postMessage": () => {} });
    const overWorker = gw.backend.createChannel(worker);
    assert.deepEqual(events.map((type) => worker.listenerCount(type)), [1, 1, 1, 1]);
    overWorker.close("done");
    assert.deepEqual(events.map((type) => worker.listenerCount(type)), [0, 0, 0, 0]);
    assert.throws(() => worker.emit("error", new Error("thrown later")), /thrown later/);
});

// A peer on a loopback channel whose answers `rewrite(header)` may replace (a header, or
// undefined to leave one as it is): { resource, offered, thrown }, where `thrown` collects what
// the trainer's receive() threw into the application.
async function peerAnswering(rewrite) {
    const thrown = [];
    const ends = [];
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new Channel({ "send": async (bytes) => {
        const { header, tensors } = decodeMessage(bytes);
        tensors.forEach((tensor) => tensor.dispose());
        const replaced = rewrite(header);
        const message = replaced === undefined ? bytes : await encodeMessage(replaced);
        setImmediate(() => {
            try {
                ends[0].receive(message);
            } catch (error) {
                thrown.push(error);
            }
        });
    } }));
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const resource = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], resource: offered } });
    return { resource, offered, thrown, "channel": ends[0] };
}

test("a reply that is not what it claims rejects its request, and throws nothing into receive()", async () => {
    const soon = (promise) => Promise.race([promise, new Promise((_, reject) => setTimeout(() => reject(new Error("still waiting")), 5000).unref())]);
    // An error whose diagnostics are none: the request is rejected with an error, not left waiting.
    let answer = (header) => (header.type === "opened" ? { "type": "error", "re": header.re, "error": { "name": "CompileError", "diagnostics": [null, 5, { "level": "error" }] } } : undefined);
    const peer = await peerAnswering((header) => answer(header));
    await assert.rejects(soon(modelOn([peer.resource])), /The other instance reports: an error/);
    // Of a CompileError's diagnostics, those that are diagnostics are kept.
    answer = (header) => (header.type === "opened" ? { "type": "error", "re": header.re, "error": { "name": "CompileError", "diagnostics": [null, { "level": "error", "message": "no kernel there" }, { "level": "loud", "message": "x" }] } } : undefined);
    await assert.rejects(soon(modelOn([peer.resource])), (error) => error instanceof gw.errors.CompileError && error.message === "no kernel there" && error.diagnostics.length === 1);
    // An answer to "open" without the compiler's notes and plans, which diagnostics() and plan() read.
    answer = (header) => (header.type === "opened" ? { ...header, "tensors": undefined, "notes": "none", "plans": null } : undefined);
    await assert.rejects(soon(modelOn([peer.resource])), /answered without its compiler's notes and plans/);
    assert.deepEqual(peer.thrown, []);
    assert.equal(peer.channel.closed, false);
    // The connection is as good as before.
    answer = () => undefined;
    const model = await soon(modelOn([peer.resource]));
    assert.equal((await model.fit(datasetOf(), { "epochs": 1 })).length, 1);
    await model.dispose();
    await gw.backend.removeResource(peer.resource);
    await gw.backend.removeResource(peer.offered);
});

test("a replica that cannot be made on another instance's resource leaves no tensors behind", async () => {
    const peer = await peerAnswering(() => undefined);
    const before = gw.memory().tensors;
    await assert.rejects(modelOn([peer.resource], { "compile": { "kernels": { "matmul": "js.matmul.nowhere" } } }), gw.errors.CompileError);
    assert.equal(gw.memory().tensors, before);
    await gw.backend.removeResource(peer.resource);
    await gw.backend.removeResource(peer.offered);
});

test("an offering instance whose onError throws still ends its channel and frees the replicas opened on it", async () => {
    // The peer's end reports what is no message to an onError that throws: handling that message
    // rejects, which must end the channel, not the queue of its messages.
    const ends = [];
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)), "onError": () => {
        throw new Error("the application's own");
    } }));
    const [mine, theirs] = ends;
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(theirs, { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": mine, "resource": offered } });
    const model = await modelOn([remote]);
    await model.fit(datasetOf(), { "epochs": 1 });
    // The replica's steps hold memory on the offered resource.
    assert.ok(gw.memory().bytes[offered] > 0);
    theirs.receive(Uint8Array.of(1, 2, 3));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(theirs.closed, true);
    assert.equal(gw.memory().bytes[offered], undefined);
    // This loopback does not tell the other end, as an application's connection would.
    mine.close("the other instance ended it");
    await assert.rejects(model.evaluate(datasetOf()), gw.errors.ResourceLostError);
    await model.dispose();
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
});

test("an \"error\" of a socket, a worker or a port ends its channel with what it says, and is no uncaught exception", () => {
    // What the "ws" package's socket is to createChannel(): an emitter with send() and readyState.
    const socket = Object.assign(new EventEmitter(), { "readyState": 1, "send": (bytes, done) => done(), "close": () => {} });
    const overSocket = gw.backend.createChannel(socket);
    const reasons = [];
    overSocket.onClose = (reason) => reasons.push(reason);
    // Without a listener, an emitter throws what it emits as "error".
    socket.emit("error", new Error("read ECONNRESET"));
    assert.equal(overSocket.closed, true);
    // A worker of worker_threads, or a port.
    const worker = Object.assign(new EventEmitter(), { "postMessage": () => {} });
    const overWorker = gw.backend.createChannel(worker);
    overWorker.onClose = (reason) => reasons.push(reason);
    worker.emit("error", new Error("boom"));
    assert.equal(overWorker.closed, true);
    // A browser's Worker: an ErrorEvent with a message; a browser's WebSocket: an event without.
    const listeners = {};
    const page = { "postMessage": () => {}, "addEventListener": (type, listener) => {
        listeners[type] = listener;
    } };
    const overPage = gw.backend.createChannel(page);
    overPage.onClose = (reason) => reasons.push(reason);
    listeners.error({ "message": "Uncaught ReferenceError: x is not defined" });
    const browserSocket = { "readyState": 1, "send": () => {}, "close": () => {}, "addEventListener": (type, listener) => {
        listeners[type] = listener;
    } };
    const overBrowserSocket = gw.backend.createChannel(browserSocket);
    overBrowserSocket.onClose = (reason) => reasons.push(reason);
    listeners.error({});
    assert.deepEqual(reasons, ["the WebSocket failed: read ECONNRESET", "the other side failed: boom", "the other side failed: Uncaught ReferenceError: x is not defined", "the WebSocket failed"]);
});
