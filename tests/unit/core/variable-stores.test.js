// The variable stores' starting values and place(): a variable's starting values are made when it
// is first used, so that one a file fills never makes them, and on a device with memory of its own
// place() puts values on the device and keeps no host copy (what import() and importWeights()
// give a file's weights with). The GPU's store is tried on a device of plain memory that records
// what it is asked to do; "wasm"'s, which keeps variables in the device's memory, on its device.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { DeviceVariableStore, MemoryVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";

// A graph of two variables whose initializer counts the times it runs.
function countingGraph() {
    const graph = new Graph();
    const counts = { "made": 0 };
    const initializer = {
        "seed": 1,
        initialize(shape) {
            counts.made++;
            return new Float64Array(shape.reduce((a, b) => a * b, 1)).fill(0.5);
        }
    };
    graph.addVariable("a", [2, 3], { initializer });
    graph.addVariable("b", [4], { initializer });
    return { graph, counts };
}

// A device with memory of its own, of float32 values in plain arrays: it records its writes.
function recordingDevice() {
    const writes = [];
    return {
        writes,
        "hostMemory": false,
        "byteLength": (dtype, count) => 4 * count,
        "allocate": (byteLength) => ({ "values": new Float32Array(byteLength / 4) }),
        write(buffer, values) {
            writes.push(values.length);
            buffer.values.set(values);
        },
        "read": async (buffer) => buffer.values.slice(),
        "submit": async () => {},
        "copy": (from, to) => to.values.set(from.values),
        "free": () => {}
    };
}

test("a GPU store makes no starting values until a variable is used, and none for one placed", async () => {
    const { graph, counts } = countingGraph();
    const device = recordingDevice();
    const store = new DeviceVariableStore(graph, device);
    assert.equal(counts.made, 0, "nothing is made with the store");

    const values = Float32Array.from([1, 2, 3, 4, 5, 6]);
    store.place("a", values);
    assert.equal(counts.made, 0, "a placed variable never makes its starting values");
    assert.deepEqual(device.writes, [6], "placed on the device at once");
    assert.throws(() => store.get("a"), /are on the device/, "no host copy is kept");
    assert.deepEqual(await store.hostData("a"), values, "read back from the device");

    assert.deepEqual(await store.hostData("b"), Float32Array.from([0.5, 0.5, 0.5, 0.5]));
    assert.equal(counts.made, 1, "the other one's when it is first read");
});

test("set() keeps the host copy and uploads when a step needs it; place() replaces what set() gave", () => {
    const { graph } = countingGraph();
    const device = recordingDevice();
    const store = new DeviceVariableStore(graph, device);
    store.set("b", Float32Array.from([1, 2, 3, 4]));
    assert.deepEqual(device.writes, [], "set() does not write");
    assert.deepEqual(store.get("b").data, Float32Array.from([1, 2, 3, 4]));
    store.deviceData("b");
    assert.deepEqual(device.writes, [4]);
    store.place("b", Float32Array.from([5, 6, 7, 8]));
    assert.throws(() => store.get("b"), /are on the device/);
    assert.deepEqual(store.deviceData("b").values, Float32Array.from([5, 6, 7, 8]), "no second upload of stale values");
    assert.deepEqual(device.writes, [4, 4]);
    assert.throws(() => store.place("b", new Float32Array(3)), /does not fit variable "b"/);
});

test("the host store makes starting values when first read too, and place() is set()", () => {
    const { graph, counts } = countingGraph();
    const store = new VariableStore(graph);
    assert.equal(counts.made, 0);
    store.place("a", new Float32Array(6).fill(2));
    assert.deepEqual(store.get("a").data, new Float32Array(6).fill(2));
    assert.equal(counts.made, 0);
    assert.deepEqual(store.get("b").data, new Float32Array(4).fill(0.5));
    assert.equal(counts.made, 1);
    const own = store.withOwn(["b"]);
    own.place("b", new Float32Array(4).fill(3));
    assert.deepEqual(own.get("b").data, new Float32Array(4).fill(3), "a store with variables of its own places its own");
    assert.deepEqual(store.get("b").data, new Float32Array(4).fill(0.5), "and leaves the shared store's");
});

test("the store in a device's own memory (\"wasm\") makes no starting values and takes no memory until a variable is used", async () => {
    const { graph, counts } = countingGraph();
    const device = await wasm.createDevice({ "resource": "wasm-lazy-store" });
    const store = new MemoryVariableStore(graph, device);
    assert.equal(counts.made, 0, "nothing is made with the store");
    assert.equal(gw.memory().bytes["wasm-lazy-store"], undefined, "and no memory is taken");

    store.place("a", new Float32Array(6).fill(2));
    assert.equal(counts.made, 0, "a placed variable never makes its starting values");
    assert.deepEqual(Array.from(store.get("a").data), new Array(6).fill(2));
    assert.equal(gw.memory().bytes["wasm-lazy-store"], 6 * 4, "memory for the placed variable alone");

    assert.deepEqual(Array.from(store.get("b").data), new Array(4).fill(0.5));
    assert.equal(counts.made, 1, "the other one's when it is first read");
    store.get("b");
    assert.equal(counts.made, 1, "and once");
    const own = store.withOwn(["b"]);
    assert.equal(counts.made, 1, "a store with variables of its own makes them when they are read too");
    assert.deepEqual(Array.from(own.get("b").data), new Array(4).fill(0.5));
    assert.equal(counts.made, 2);
    own.dispose();
    store.dispose();
    assert.equal(gw.memory().bytes["wasm-lazy-store"], undefined);
    device.destroy();
});
