// Edge cases of remote resources: their channels (src/backend/remote/), and the steps of a model on
// a local and a remote resource (src/model/parallel.js), each a bug that was fixed.

import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { TRANSMIT } from "../../../src/backend/remote/channel.js";
import { decodeMessage } from "../../../src/backend/remote/messages.js";
import { Replica } from "../../../src/model/replica.js";
import { groupsOf } from "../../../src/model/values.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

const settled = () => new Promise((resolve) => setImmediate(resolve));

test("a socket of the \"ws\" package, which has addEventListener() too, tells the channel when each message was handed over", async () => {
    // As the "ws" package's WebSocket is: an emitter, with addEventListener() beside on(), whose
    // send() takes a callback, called once the message is written (or with what failed).
    const done = [];
    const socket = Object.assign(new EventEmitter(), {
        "readyState": 1,
        "binaryType": "nodebuffer",
        "sent": [],
        "send": (bytes, callback) => {
            socket.sent.push(bytes[0]);
            done.push(callback);
        },
        "close": () => {}
    });
    socket.addEventListener = (type, listener) => socket.on(type, (data) => listener(type === "message" ? { data } : data));
    const channel = gw.backend.createChannel(socket);
    const reasons = [];
    channel.onClose = (reason) => reasons.push(reason);
    channel[TRANSMIT](Uint8Array.of(1));
    channel[TRANSMIT](Uint8Array.of(2));
    channel[TRANSMIT](Uint8Array.of(3));
    await settled();
    // The second message waits until the socket has written the first.
    assert.deepEqual(socket.sent, [1]);
    assert.equal(typeof done[0], "function");
    done[0]();
    await settled();
    assert.deepEqual(socket.sent, [1, 2]);
    // A send that fails ends the channel, and the messages after it are not sent.
    done[1](new Error("write EPIPE"));
    await settled();
    assert.equal(channel.closed, true);
    assert.deepEqual(reasons, ["sending failed: write EPIPE"]);
    assert.deepEqual(socket.sent, [1, 2]);
});

// Resolves once messages that were on their way through a loopback of eventsOf() have arrived.
async function remoteIsIdle() {
    for (let turn = 0; turn < 10; turn++) {
        await settled();
    }
}

// Trains a model for an epoch of 3 steps on a local resource and one behind a loopback channel,
// in the order `place` gives them, and returns what happened, in order: "load" (a sample),
// "send <type>" and "answer <type>" (a message each way), "local <step>" (a step here starts).
// The epoch before it is not listed: in it, the replicas get the weights for the first time.
async function eventsOf(t, place) {
    const events = [];
    const ends = [];
    const end = (label, other) => new gw.backend.Channel({
        "send": async (bytes) => {
            // As a connection that takes a while to take a message.
            await settled();
            const { header, tensors } = decodeMessage(bytes);
            tensors.forEach((tensor) => tensor.dispose());
            events.push(`${label} ${header.type}`);
            setImmediate(() => ends[other].receive(bytes));
        }
    });
    ends.push(end("send", 1), end("answer", 0));
    const run = Replica.prototype.run;
    t.mock.method(Replica.prototype, "run", function (name, ...rest) {
        events.push(`local ${name}`);
        return run.call(this, name, ...rest);
    });
    const local = await gw.backend.addResource({ "backend": CPU.name });
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(input);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(hidden)], "resources": place(local, remote),
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam()
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => {
        events.push("load");
        return { "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) };
    }, { "batch": 4 });
    dataset.add(...waveSamples(12));
    await model.fit(arrayDataset(waveSamples(4), { "batch": 4 }), { "epochs": 1 });
    await remoteIsIdle();
    events.length = 0;
    await model.fit(dataset, { "epochs": 1 });
    // The last step's weights are sent without waiting for an answer: read here, after them.
    await remoteIsIdle();
    const seen = [...events];
    await model.dispose();
    for (const id of [remote, offered, local]) {
        await gw.backend.removeResource(id);
    }
    return seen;
}

test("another instance has its share of a batch before a local CPU step takes the thread, so that both compute at once", async (t) => {
    const events = await eventsOf(t, (local, remote) => [local, remote]);
    const steps = events.filter((event) => ["send run", "local gradients"].includes(event));
    assert.deepEqual(steps, new Array(3).fill(["send run", "local gradients"]).flat());
});

test("on several resources the next batch is loaded while a step runs", async (t) => {
    const events = await eventsOf(t, (local, remote) => [local, remote]);
    const update = events.indexOf("local update");
    assert.equal(events.slice(0, update).filter((event) => event === "load").length, 8, "the samples of two batches, before the first step's update");
});

test("the weights travel in one message, and a remote primary's are read in one round trip", async (t) => {
    const count = (events, event) => events.filter((each) => each === event).length;
    // The model has four variables; per step: the share, then the new weights.
    const local = await eventsOf(t, (here, there) => [here, there]);
    assert.deepEqual([count(local, "send run"), count(local, "send set"), count(local, "send read")], [3, 3, 0]);
    t.mock.restoreAll();
    // The share, the update with the averaged gradients, and the new weights read.
    const remote = await eventsOf(t, (here, there) => [there, here]);
    assert.deepEqual([count(remote, "send run"), count(remote, "send set"), count(remote, "send read")], [6, 0, 3]);
});

test("a local step does not wait for a message that can no longer be sent", async () => {
    // A connection that never finishes taking a step's message, and ends while it is being sent.
    const ends = [];
    let stuck = false;
    ends.push(new gw.backend.Channel({
        "send": (bytes) => {
            if (decodeMessage(bytes).header.type === "run" && !stuck) {
                stuck = true;
                setImmediate(() => ends[0].close("cut"));
                return new Promise(() => {});
            }
            setImmediate(() => ends[1].receive(bytes));
            return undefined;
        }
    }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    const local = await gw.backend.addResource({ "backend": CPU.name });
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const input = new gw.layers.Input({ "shape": [8] });
    const model = await gw.model.create({
        "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(input)], "resources": [local, remote],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam()
    });
    await assert.rejects(model.fit(arrayDataset(waveSamples(8), { "batch": 4 }), { "epochs": 1 }), (error) => error instanceof gw.errors.ResourceLostError && error.message.includes("cut"));
    await gw.backend.removeResource(remote);
    assert.equal((await model.fit(arrayDataset(waveSamples(8), { "batch": 4 }), { "epochs": 1 })).length, 1);
    await model.dispose();
    for (const id of [offered, local]) {
        await gw.backend.removeResource(id);
    }
});

test("variables travel in groups of a limited size, in order; a larger one alone", () => {
    const sizes = { "a": 3, "b": 4, "c": 4, "d": 20, "e": 1, "f": 0 };
    const sized = { "getVariable": (name) => ({ "shape": [sizes[name]] }) };
    assert.deepEqual(groupsOf(sized, Object.keys(sizes), 8), [["a", "b"], ["c"], ["d"], ["e", "f"]]);
    assert.deepEqual(groupsOf(sized, []), []);
});

test("a link is measured although the handshake waited for the other instance to start", async () => {
    // The other side offers its resource 300 ms late, as a worker that loads the library does: its
    // channel holds the handshake until then, whose round trip looks like 300 ms of latency, which
    // the pings after it correct.
    const { ends } = linkedChannels(gw, { "bandwidth": 20e6, "latency": 0.002 });
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    setTimeout(() => gw.backend.offerResources(ends[1], { "resources": [offered] }), 300);
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    // Samples of 80 KB a batch: every step is a large request.
    const input = new gw.layers.Input({ "shape": [5000] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD(), "resources": [remote] });
    await model.fit(arrayDataset(Array.from({ "length": 16 }, () => ({ "x": new Array(5000).fill(0.1), "y": [0, 1] })), { "batch": 4 }), { "epochs": 2 });
    const { link } = gw.backend.listResources().find((info) => info.id === remote);
    // Not the handshake's 300 ms: a busy CPU (other test files beside this one) stretches the
    // 2 ms of the link's timers, to 15 ms once.
    assert.ok(link !== undefined && link.latency < 0.05, JSON.stringify(link));
    await model.dispose();
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
});

// A fixed bug: the trainer noted a batch's samples as kept on the other instance before the run
// was answered; a loader that failed there once left them noted, and every later run named
// samples that were never kept.
test("a remote loader that fails once does not leave its samples noted as kept: the next fit() trains", async () => {
    const load = async ({ index }) => ({ "x": new gw.data.Tensor(Float32Array.from({ "length": 50 }, (_, at) => Math.sin(index * 0.3 + at)), [50]), "y": new gw.data.Tensor([Math.cos(index)], [1]) });
    let failures = 1;
    const { ends } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const local = await gw.backend.addResource({ "backend": "js" });
    gw.backend.offerResources(ends[1], { "resources": [local], "loaders": { "waves": async (definition) => {
        if (definition.index === 3 && failures-- > 0) {
            throw new Error("file not there yet");
        }
        return load(definition);
    } } });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": local } });
    const input = new gw.layers.Input({ "shape": [50] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 1 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [remote] });
    const dataset = new gw.data.Dataset(load, { "batch": 8, "remoteLoader": "waves", "cacheMemory": { "remote": "1MB" } });
    dataset.add(...Array.from({ "length": 32 }, (_, index) => ({ index })));
    await assert.rejects(model.fit(dataset, { "epochs": 1 }), /file not there yet/);
    assert.equal((await model.fit(dataset, { "epochs": 1 })).length, 1);
    await model.dispose();
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(local);
});

// A fixed bug [security]: the rows of a run were assembled into an array of numbers times the
// width of a fed tensor, which may have no rows at all, before any row was looked for: a message
// of a few hundred bytes made the offering instance allocate what the sender chose.
test("an offering instance looks for a run's rows before it makes room for them", async () => {
    const { KeptRows } = await import("../../../src/model/remote/rows.js");
    const rows = new KeptRows(1024, new Map());
    const wide = new gw.data.Tensor(new Float32Array(0), [0, 2 ** 24]);
    const named = { "numbers": [0, 1, 2, 3], "inputs": ["x"], "sent": [false, false, false, false], "keep": [false, false, false, false], "counts": { "x": 1, "y": 0 } };
    await assert.rejects(Promise.resolve().then(() => rows.assemble(named, { "x": wide })), /named sample 0, which is not kept here/);
    await assert.rejects(Promise.resolve().then(() => rows.assemble({ ...named, "numbers": [0, 0, 0, 0] }, { "x": wide })), /name a sample more than once/);
    wide.dispose();
});

test("a Channel and a dtype class refuse options they do not have", () => {
    assert.throws(() => new gw.backend.Channel({ "send": () => {}, "onclose": () => {} }), /The options of a Channel: there is no option "onclose"/);
    assert.throws(() => new gw.dtypes.Integer({ "bits": 8, "sign": false }), /The options of an Integer dtype: there is no option "sign"/);
    assert.throws(() => new gw.dtypes.Float({ "exponentBits": 4, "mantissaBits": 3, "inf": true }), /The options of a Float dtype: there is no option "inf"/);
    assert.throws(() => new gw.dtypes.Codebook({ "levels": [0, 1], "bit": 1 }), /The options of a Codebook dtype: there is no option "bit"/);
});
