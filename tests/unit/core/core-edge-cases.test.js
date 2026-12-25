// Edge cases of the data layer: dtypes, tensors, random numbers and datasets.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { castValues, getDType, hasDType, inferDType, listDTypes, promote } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { deserializeGraph, serializeGraph } from "../../../src/core/graph/serialize.js";
import { hashString, philox, Random } from "../../../src/core/random.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { BATCHES } from "../../../src/data/dataset.js";
import { describe } from "../../../src/data/sample.js";
import { evaluate, newGraph } from "../../helpers/helpers.js";

const { Dataset } = gw.data;

// --- Tensors ----------------------------------------------------------------------------------

test("fromBytes copies a Node Buffer, whose slice() would be a view", async () => {
    const before = gw.memory().bytes.host;
    // A small Buffer lives in a shared pool of 8 KB.
    const pooled = Buffer.from(new Uint8Array(new Float32Array([1]).buffer));
    using one = Tensor.fromBytes(pooled, [1], "float32");
    assert.deepEqual(Array.from(await one.data()), [1]);
    assert.equal(gw.memory().bytes.host, before + 4);

    const own = Buffer.alloc(2);
    own[0] = 0x21;
    using nibbles = Tensor.fromBytes(own, [4], "int4");
    own[0] = 0x77;
    assert.deepEqual(Array.from(await nibbles.data()), [1, 2, 0, 0]);

    // A Buffer is a Uint8Array, also where the dtype is inferred.
    using inferred = new Tensor(Buffer.from([1, 2]), [2]);
    assert.equal(inferred.dtype, "uint8");
    assert.equal(inferDType(Buffer.from([1])).name, "uint8");
});

test("a bool tensor holds 0 and 1, whatever it is made from", async () => {
    using fromTyped = new Tensor(Uint8Array.of(0, 5, 255), [3], { "dtype": "bool" });
    assert.deepEqual(Array.from(await fromTyped.data()), [0, 1, 1]);
    using fromBytes = Tensor.fromBytes(Uint8Array.of(0, 5), [2], "bool");
    assert.deepEqual(Array.from(await fromBytes.data()), [0, 1]);
    assert.deepEqual(Array.from(await fromBytes.data("int32")), [0, 1]);

    const { graph, ops } = newGraph();
    const x = ops.input("x", [3], "bool");
    const [same, counted] = await evaluate(graph, [ops.cast(x, "bool"), ops.add(x, x)], { "feeds": { "x": [Uint8Array.of(2, 0, 1), [3], "bool"] } });
    assert.deepEqual(same.values, [1, 0, 1]);
    assert.deepEqual(counted.values, [2, 0, 2]);
});

test("plain arrays must hold numbers", () => {
    assert.throws(() => new Tensor([[1, 2]], [1]), /element 0 is an array \(values are given flat, with a shape\)/);
    assert.throws(() => new Tensor([1, "2"], [2]), /element 1 is string/);
    assert.throws(() => new Tensor([1, undefined], [2], { "dtype": "int4" }), /element 1 is undefined/);
    const { ops } = newGraph();
    assert.throws(() => ops.constant([[1, 2], [3, 4]]), /A constant must hold numbers/);
});

// --- Dtypes -----------------------------------------------------------------------------------

test("two names for one layout do not widen when they are mixed", () => {
    // The industry name, whatever the order of the operands.
    for (const [industry, layout] of [["fp4_e2m1", "float4_e2m1"], ["fp8_e4m3", "float8_e4m3_nan"], ["bfloat16", "float16_e8m7_ieee"], ["fp8_e5m2", "float8_e5m2_ieee"]]) {
        assert.equal(promote(industry, layout), industry);
        assert.equal(promote(layout, industry), industry);
    }
    // Different layouts still widen.
    assert.equal(promote("fp4_e2m1", "fp8_e4m3"), "float32");
    assert.equal(promote("float8_e4m3", "fp8_e4m3"), "float32");
});

test("two names for one layout can be fed and assigned as each other", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2], "fp8_e4m3");
    const state = graph.addVariable("state", [2], { "dtype": "float8_e4m3_nan", "trainable": false });
    ops.assign(state, ops.add(x, x));
    const variables = new VariableStore(graph);
    const [fed] = await evaluate(graph, [x], { "feeds": { "x": [[0.5, -3], [2], "float8_e4m3_nan"] }, variables });
    // The value takes the name of the input.
    assert.deepEqual(fed, { "shape": [2], "dtype": "fp8_e4m3", "values": [0.5, -3] });
    assert.deepEqual(Array.from(variables.get("state").data), [1, -6]);
    // A different layout is still refused.
    assert.throws(() => ops.assign(state, ops.cast(x, "float8_e4m3")), /has dtype float8_e4m3_nan, but the assigned value has dtype float8_e4m3/);
});

test("a layout has one name: no leading zeros", () => {
    assert.equal(hasDType("float08_e04m03"), false);
    assert.equal(hasDType("float8_e4m03"), false);
    assert.throws(() => getDType("float08_e4m3"), /Unknown dtype/);
    assert.equal(hasDType("float8_e7m0"), true);
});

test("asking whether a dtype exists does not create it", () => {
    assert.equal(hasDType("int27"), true);
    assert.equal(hasDType("float11_e4m6_nan"), true);
    assert.ok(!listDTypes().includes("int27"));
    assert.ok(!listDTypes().includes("float11_e4m6_nan"));
    getDType("int27");
    assert.ok(listDTypes().includes("int27"));
});

test("packed integers saturate, however large an intermediate result gets", async () => {
    const { graph, ops } = newGraph();
    const row = ops.input("row", [1, 3], "uint15");
    const column = ops.input("column", [3, 1], "uint15");
    const many = ops.input("many", [70000], "uint13");
    const wide = ops.input("wide", [2], "int10");
    const feeds = {
        "row": [[32767, 32767, 32767], [1, 3], "uint15"],
        "column": [[32767, 32767, 32767], [3, 1], "uint15"],
        "many": [new Array(70000).fill(8191), [70000], "uint13"],
        "wide": [[-512, -512], [2], "int10"]
    };
    const [product, sum, negative] = await evaluate(graph, [ops.matmul(row, column), ops.reduceSum(many), ops.reduceSum(wide)], { feeds });
    assert.deepEqual(product.values, [32767]);
    assert.deepEqual(sum.values, [8191]);
    assert.deepEqual(negative.values, [-512]);
    assert.equal(getDType("int4").array, Float64Array);
});

test("the NaN of an IEEE layout is the quiet NaN", async () => {
    using half = new Tensor([NaN], [1], { "dtype": "float16_e5m10_ieee" });
    assert.deepEqual(Array.from(await half.bytes()), [0x00, 0x7e]);
    using brain = new Tensor([NaN], [1], { "dtype": "bfloat16" });
    assert.deepEqual(Array.from(await brain.bytes()), [0xc0, 0x7f]);
    using small = new Tensor([NaN], [1], { "dtype": "fp8_e5m2" });
    assert.deepEqual(Array.from(await small.bytes()), [0x7e]);
    assert.ok(Number.isNaN((await brain.data())[0]));
});

test("codebooks: levels are checked as float32, and generated names cannot be confused", () => {
    const { Codebook } = gw.dtypes;
    assert.throws(() => new Codebook({ "levels": [0, 1e39] }), /finite numbers/);
    assert.throws(() => new Codebook({ "levels": [0, "1"] }), /finite numbers/);
    assert.throws(() => new Codebook({ "levels": new Array(65537).fill(0) }), /at most 65536 levels/);

    const first = new Codebook({ "levels": [-2, 0.25, 7] });
    const again = new Codebook({ "levels": [-2, 0.25, 7] });
    assert.equal(again.name, first.name);
    assert.deepEqual(again.levels, [-2, 0.25, 7]);
    assert.ok(Object.isFrozen(again.levels));
    // The levels of the dtype are float32 values.
    assert.deepEqual(new Codebook({ "levels": [0.1] }).levels, [Math.fround(0.1)]);
    assert.deepEqual(Array.from(castValues([0.2], new Codebook({ "levels": [0.1, 5] }))), [Math.fround(0.1)]);
});

test("dtype descriptions are not constructed directly", () => {
    assert.throws(() => new gw.dtypes.DType(), /gw.dtypes.Integer, Float or Codebook/);
});

// --- Random -----------------------------------------------------------------------------------

test("seeds are unsigned 32-bit integers", () => {
    for (const seed of [1.7, -1, 2 ** 32, "7", NaN]) {
        assert.throws(() => new Random(seed), /integer from 0 to 4294967295/, String(seed));
    }
    assert.throws(() => new Dataset(async () => ({}), { "seed": 2 ** 40 }), /"seed" must be an integer from 0/);
    assert.throws(() => new Dataset(async () => ({}), { "cacheMemory": "5 apples" }), /"cacheMemory"/);
    assert.throws(() => new gw.initializers.HeNormal({ "seed": "x" }), /"seed" must be an integer from 0/);
    assert.equal(new gw.initializers.HeNormal({ "seed": 4294967295 }).seed, 4294967295);
});

test("the sequence of a stream is fixed: blocks in order, each handed out last word first", () => {
    const random = new Random(7, "sequence");
    const drawn = Array.from({ "length": 9 }, () => random.uint32());
    const again = new Random(7, "sequence");
    assert.deepEqual(Array.from({ "length": 9 }, () => again.uint32()), drawn);
    // Other backends must produce the same numbers, so the rule is pinned: the block function
    // (checked against the published vectors in random.test.js) with the block number as
    // the counter, and the seed and the hashed name as the key.
    const key = [7, hashString("sequence")];
    const blocks = [0, 1, 2].map((block) => philox([block, 0, 0, 0], key));
    assert.deepEqual(drawn, blocks.flatMap((block) => [...block].reverse()).slice(0, 9));
});

// --- Datasets ---------------------------------------------------------------------------------

const scalar = (value) => new Tensor([value], [1]);

async function drain(dataset) {
    const sizes = [];
    for await (const batch of dataset[BATCHES]()) {
        sizes.push(batch.size);
        batch.dispose();
    }
    return sizes;
}

test("a dataset frees every tensor when a batch cannot be built", async () => {
    const before = gw.memory().tensors;

    // "x" stacks, "y" does not: the stacked "x" must not stay behind.
    const uneven = new Dataset(async (n) => ({ "x": scalar(n), "y": new Tensor(new Array(n).fill(0), [n]) }), { "batch": 2 });
    uneven.add(1, 2);
    await assert.rejects(drain(uneven), /same shapes and dtypes/);
    assert.equal(gw.memory().tensors, before);

    // A sample with more tensors than the first one.
    const growing = new Dataset(async (n) => ({ "x": n === 1 ? scalar(1) : [scalar(2), scalar(3)], "y": scalar(0) }), { "batch": 2 });
    growing.add(1, 2);
    await assert.rejects(drain(growing), /same number of tensors, but "x" has 1 in one sample and 2 in another/);
    assert.equal(gw.memory().tensors, before);

    // A sample that is not { x, y } of tensors: the tensor it does hold is freed.
    const broken = new Dataset(async (n) => ({ "x": scalar(n), "y": 5 }));
    broken.add(1);
    await assert.rejects(drain(broken), /"y" is not/);
    assert.equal(gw.memory().tensors, before);
});

test("after a loader fails, the entries that are left are not loaded", async () => {
    let calls = 0;
    const dataset = new Dataset(async (n) => {
        calls++;
        if (n === 0) {
            throw new Error("no such file");
        }
        return { "x": scalar(n), "y": scalar(n) };
    }, { "batch": 50, "concurrency": 2 });
    dataset.add(...Array.from({ "length": 50 }, (_, index) => index));
    const before = gw.memory().tensors;
    await assert.rejects(drain(dataset), /no such file/);
    assert.ok(calls <= 3, `${calls} loader calls`);
    assert.equal(gw.memory().tensors, before);
});

test("two passes over a cached dataset at once do not leak or count twice", async () => {
    const before = gw.memory().tensors;
    const dataset = new Dataset(async (n) => {
        await new Promise((resolve) => setTimeout(resolve, 1));
        return { "x": scalar(n), "y": scalar(n) };
    }, { "cacheMemory": 16 });
    dataset.add(1, 2);
    assert.deepEqual(await Promise.all([drain(dataset), drain(dataset)]), [[1, 1], [1, 1]]);
    // Both samples are cached once: 2 samples of 2 tensors.
    assert.equal(gw.memory().tensors, before + 4);
    // The budget of 16 bytes holds exactly these two; nothing was counted twice.
    assert.deepEqual(await drain(dataset), [1, 1]);
    dataset.dispose();
    assert.equal(gw.memory().tensors, before);
});

test("disposing a dataset while a batch is being built does not break that batch", async () => {
    const before = gw.memory().tensors;
    let dataset = null;
    let loaded = 0;
    dataset = new Dataset(async (n) => {
        loaded++;
        if (loaded === 4) {
            // The first sample of this batch comes from the cache; free the cache now.
            dataset.dispose();
        }
        return { "x": scalar(n), "y": scalar(n) };
    }, { "batch": 2, "cacheMemory": 8 });
    dataset.add(1, 2);
    assert.deepEqual(await drain(dataset), [2]);   // caches sample 1; sample 2 does not fit
    assert.deepEqual(await drain(dataset), [2]);   // loader call 3
    assert.deepEqual(await drain(dataset), [2]);   // loader call 4 disposes the cache meanwhile
    dataset.dispose();
    assert.equal(gw.memory().tensors, before);
});

test("a dataset's loader is called as a plain function: it does not get the dataset as `this`", async () => {
    const seen = [];
    const dataset = new Dataset(async function (n) {
        seen.push(this);
        return { "x": scalar(n), "y": scalar(n) };
    });
    dataset.add(1);
    await drain(dataset);
    assert.deepEqual(seen, [undefined]);
});

test("a definition that JSON cannot describe is described with String() in messages", () => {
    const cyclic = {};
    cyclic.self = cyclic;
    assert.equal(describe(undefined), "undefined");
    assert.equal(describe(10n), "10");
    assert.equal(describe(Symbol("file")), "Symbol(file)");
    assert.equal(describe(cyclic), "[object Object]");
    assert.equal(describe({ "file": "a.png" }), "{\"file\":\"a.png\"}");
    // Long JSON is cut at 200 characters.
    assert.equal(describe("x".repeat(300)), `"${"x".repeat(199)}...`);
});

test("an op's typed-array attribute is saved with its type, a constant's in its dtype", async () => {
    const { deserializeGraph, serializeGraph } = await import("../../../src/core/graph/serialize.js");
    gw.ops.define({
        "name": "edgeAddTable", "inputs": ["x"], "attrs": { "table": { "type": "values" } }, "args": ["table"],
        "shape": ([x]) => x, "dtype": ([x]) => x,
        "reference": ([x], { table }) => Float32Array.from(x.data, (value, index) => value + table[index])
    });
    const { graph, ops } = newGraph();
    ops.edgeAddTable(ops.add(ops.input("x", [3]), ops.constant([1, 2, 3], [3], "fp8_e4m3")), new Int16Array([-1, 0, 300]));
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    const [constant, , added] = data.nodes.slice(1);
    assert.equal(constant.attrs.value.array, undefined);
    assert.equal(added.attrs.table.array, "Int16Array");
    const back = deserializeGraph(data);
    assert.deepEqual(back.nodes.at(-1).attrs.table, new Int16Array([-1, 0, 300]));
    assert.deepEqual(back.nodes[1].attrs.value, graph.nodes[1].attrs.value);
    data.nodes.at(-1).attrs.table.array = "Array";
    assert.throws(() => deserializeGraph(data), /stored as Array of 6 bytes, which is not a typed array of numbers/);
});

// --- Fixes of the review of 2026-12-03 ----------------------------------------------------------

test("a nested array is told to be flat, whatever its length", () => {
    assert.throws(() => new Tensor([[1, 2], [3, 4]], [2, 2]), /element 0 is an array \(values are given flat, with a shape\)/);
    assert.throws(() => new Tensor([1, 2, 3], [2, 2]), /Shape \[2, 2\] needs 4 values, but got 3/);
});

test("the layout names of float16 and float32 are the native dtypes", async () => {
    assert.equal(getDType("float32_e8m23_ieee"), getDType("float32"));
    assert.equal(hasDType("float32_e8m23_ieee"), true);
    assert.equal(promote("float32_e8m23_ieee", "float32"), "float32");
    assert.ok(!listDTypes().includes("float32_e8m23_ieee"));
    using single = new Tensor([1e39, 0.1], [2], { "dtype": "float32_e8m23_ieee" });
    assert.equal(single.dtype, "float32");
    assert.deepEqual(Array.from(await single.data()), [Infinity, Math.fround(0.1)]);
    assert.equal(new gw.dtypes.Float({ "exponentBits": 8, "mantissaBits": 23, "infinity": true }).name, "float32");
    if (typeof Float16Array === "function") {
        assert.equal(getDType("float16_e5m10_ieee"), getDType("float16"));
        using half = new Tensor([70000], [1], { "dtype": "float16_e5m10_ieee" });
        assert.equal(half.dtype, "float16");
        // The native type does not saturate.
        assert.deepEqual(Array.from(await half.data()), [Infinity]);
        assert.equal(new gw.dtypes.Float({ "exponentBits": 5, "mantissaBits": 10, "infinity": true }).name, "float16");
    }
    // Other layouts of those widths are packed, and saturate.
    assert.ok(getDType("float16_e6m9_ieee").packed);
});

test("a named codebook may be described again, with the same levels only", async () => {
    const { Codebook } = gw.dtypes;
    const { deserializeGraph } = await import("../../../src/core/graph/serialize.js");
    const first = new Codebook({ "levels": [-3, 0, 3], "name": "edge_named_codebook" });
    assert.equal(new Codebook({ "levels": [-3, 0, 3], "name": "edge_named_codebook" }).name, first.name);
    assert.throws(() => new Codebook({ "levels": [-3, 0, 4], "name": "edge_named_codebook" }), /already defined, as a codebook with other levels or bits/);
    assert.throws(() => new Codebook({ "levels": [-3, 0, 3], "bits": 3, "name": "edge_named_codebook" }), /already defined/);
    assert.throws(() => new Codebook({ "levels": [-3, 0, 3], "name": "int5" }), /"int5" is already defined\.$/);
    assert.throws(() => new Codebook({ "levels": [0, 1], "name": "" }), /name must be a non-empty string/);
    // Defined by a saved graph first, then described by the application.
    const levels = { "bytes": Buffer.from(Float32Array.from([-1, 0, 1]).buffer).toString("base64") };
    deserializeGraph({ "format": 4, "dtypes": [{ "name": "edge_loaded_codebook", "bits": 2, levels }], "variables": [], "nodes": [] });
    assert.deepEqual(new Codebook({ "levels": [-1, 0, 1], "name": "edge_loaded_codebook" }).levels, [-1, 0, 1]);
});

test("a codebook's levels are numbers, also where a like codebook exists", () => {
    const { Codebook } = gw.dtypes;
    new Codebook({ "levels": [0, 1] });
    assert.throws(() => new Codebook({ "levels": [0, "1"] }), /finite numbers/);
    assert.throws(() => new Codebook({ "levels": [0, null] }), /finite numbers/);
});

test("a reshape with a -1 that cannot be says why", () => {
    const { ops } = newGraph();
    const { BATCH } = gw.ops;
    const x = ops.input("x", [BATCH, 6, 4]);
    assert.throws(() => ops.reshape(x, [BATCH, 1, BATCH, -1]), /Cannot reshape \[batch, 6, 4\] to \[batch, 1, batch, -1\]: the batch dimension must stay, as one dimension/);
    const empty = ops.input("empty", [BATCH, 0, 3]);
    assert.throws(() => ops.reshape(empty, [-1, 3]), /Cannot reshape \[batch, 0, 3\] to \[-1, 3\]: the tensor has no elements/);
    assert.deepEqual(ops.reshape(empty, [BATCH, -1, 3]).shape, [BATCH, 0, 3]);
});

test("an optional typed-array attribute that is not set is saved and loaded", async () => {
    const { deserializeGraph, serializeGraph } = await import("../../../src/core/graph/serialize.js");
    gw.ops.define({
        "name": "edgeOptionalTable", "inputs": ["x"], "attrs": { "table": { "type": "values", "default": null } }, "args": ["table"],
        "shape": ([x]) => x, "dtype": ([x]) => x,
        "reference": ([x], { table }) => Float32Array.from(x.data, (value, index) => value + (table?.[index] ?? 0))
    });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    ops.edgeOptionalTable(x);
    ops.edgeOptionalTable(x, new Float32Array([-0, NaN]));
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    assert.equal(data.nodes[1].attrs.table, null);
    const back = deserializeGraph(data);
    assert.equal(back.nodes[1].attrs.table, null);
    assert.deepEqual(back.nodes[2].attrs.table, new Float32Array([-0, NaN]));
    // A required one is still required, and what is not bytes is named for what it is.
    data.nodes[2].attrs.table = [1, 2];
    assert.throws(() => deserializeGraph(data), /An attribute's values .* must be stored as \{ bytes \}/);
    const constant = JSON.parse(JSON.stringify(serializeGraph(graph)));
    constant.nodes.push({ "op": "constant", "version": 1, "inputs": [], "attrs": { "value": null, "shape": [1], "dtype": "float32" }, "scope": null });
    assert.throws(() => deserializeGraph(constant), /attribute "value" must be of type values/);
});

test("a damaged node of a saved graph is refused as damage", async () => {
    const { deserializeGraph, serializeGraph } = await import("../../../src/core/graph/serialize.js");
    const { graph, ops } = newGraph();
    ops.relu(ops.input("x", [2]));
    const saved = () => JSON.parse(JSON.stringify(serializeGraph(graph)));
    for (const damage of [(node) => { node.attrs = null; }, (node) => { node.attrs = [1]; }, (node) => { node.attrs = "x"; }, (node) => { node.inputs = null; }, (node) => { node.inputs = [0]; }]) {
        const data = saved();
        damage(data.nodes[1]);
        assert.throws(() => deserializeGraph(data), /Node 1 \("relu"\) is damaged/);
    }
    const missing = saved();
    missing.nodes[1] = null;
    assert.throws(() => deserializeGraph(missing), /Node 1 \("undefined"\) is damaged/);
    assert.throws(() => deserializeGraph({ "format": 4, "variables": [] }), /array of nodes and an array of variables/);
    // An input that is no pair of whole numbers is damage too, not a reference to "node undefined".
    const { pruneGraphData } = await import("../../../src/core/graph/serialize.js");
    for (const inputs of [[[]], [[null, 0]], [["0", 0]], [[0]], [[0, 0, 0]], [[0.5, 0]]]) {
        const data = saved();
        data.nodes[1].inputs = inputs;
        assert.throws(() => deserializeGraph(data), (error) => error instanceof TypeError && /Node 1 \("relu"\) is damaged/.test(error.message));
        assert.throws(() => pruneGraphData(data, [1]), (error) => error instanceof TypeError && /Node 1: its inputs must be stored as an array of pairs/.test(error.message));
    }
    const forward = saved();
    forward.nodes[1].inputs = [[1, 0]];
    assert.throws(() => pruneGraphData(forward, [1]), /Node 1 refers to node 1, which does not exist before it/);
});

// A fixed bug: atob() refused them with a DOMException that said "Invalid character".
test("bytes of a saved graph that are not base64 text are refused as damage", async () => {
    const { deserializeGraph, serializeGraph } = await import("../../../src/core/graph/serialize.js");
    const { graph, ops } = newGraph();
    ops.neg(ops.constant([1, 2], [2]));
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    data.nodes[0].attrs.value.bytes = "not base64!";
    assert.throws(() => deserializeGraph(data), (error) => error instanceof TypeError && /An attribute's values are damaged: they are stored as base64 text/.test(error.message));
    const levels = { "format": 5, "dtypes": [{ "name": "edge-base64", "bits": 1, "levels": { "bytes": "*" } }], "variables": [], "nodes": [] };
    assert.throws(() => deserializeGraph(levels), (error) => error instanceof TypeError && /The levels of dtype "edge-base64" are damaged/.test(error.message));
});

test("a saved graph's scopes hold no control characters", async () => {
    const { deserializeGraph, serializeGraph } = await import("../../../src/core/graph/serialize.js");
    const { graph, ops } = newGraph();
    graph.scope = "dense 1 (é)";
    ops.relu(ops.input("x", [2]));
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    assert.equal(deserializeGraph(data).nodes[1].scope, "dense 1 (é)");
    for (const scope of ["a\nb", "a\u0000", "\tb", "a\u001fb", "a\u007f", "a\r"]) {
        data.nodes[1].scope = scope;
        assert.throws(() => deserializeGraph(data), /Node 1 \("relu"\): the scope must not hold control characters/);
    }
});

test("a Tensor refuses options it does not have, and a disposed one rejects where it gives a Promise", async () => {
    assert.throws(() => new gw.data.Tensor([1, 2], [2], "int8"), /The options of a Tensor must be an object/);
    assert.throws(() => new gw.data.Tensor([1, 2], [2], { "dtyp": "int8" }), /The options of a Tensor: there is no option "dtyp". The options: dtype/);
    assert.throws(() => new gw.data.Tensor([1, 2], [2], null), /The options of a Tensor must be an object/);
    await assert.rejects(gw.data.Tensor.fromPixels({ "data": new Uint8ClampedArray(4), "width": 1, "height": 1 }, { "channel": 3 }), /The options of Tensor.fromPixels\(\): there is no option "channel"/);
    const tensor = new gw.data.Tensor(new Float32Array(12), [2, 2, 3]);
    tensor.dispose();
    await assert.rejects(tensor.toPixels({ "data": new Uint8ClampedArray(16), "width": 2, "height": 2 }), /This tensor has been disposed/);
    await assert.rejects(tensor.toBuffer({}), /This tensor has been disposed/);
});

test("a serialized graph keeps a number attribute of -0, and the codebook of an attribute of any name", () => {
    const graph = new Graph();
    const ops = createBuilder(graph);
    ops.pad(ops.constant([1, 2], [2]), [1, 1], "constant", -0);
    const loaded = deserializeGraph(JSON.parse(JSON.stringify(serializeGraph(graph))));
    assert.ok(Object.is(loaded.nodes.at(-1).attrs.value, -0));
    gw.ops.define({ "name": "edgeCasesTabled", "inputs": ["x"], "attrs": { "target": { "type": "dtype", "default": null } }, "args": ["target"], "shape": ([x]) => x, "dtype": ([x]) => x, "decompose": (builder, [x]) => builder.identity(x) });
    const tabled = new Graph();
    createBuilder(tabled).edgeCasesTabled(createBuilder(tabled).input("x", [2]), new gw.dtypes.Codebook({ "levels": [-2, 0, 2], "name": "edgeCasesLevels" }));
    assert.deepEqual(serializeGraph(tabled).dtypes.map(({ name }) => name), ["edgeCasesLevels"]);
});

test("a decomposition that returns no value, and a -1 for a value of two batch dimensions, are refused in words", async () => {
    gw.ops.define({ "name": "edgeCasesNoReturn", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "decompose": (builder, [x]) => { builder.add(x, 1); } });
    const graph = new Graph();
    const ops = createBuilder(graph);
    const x = ops.input("x", [2]);
    await assert.rejects(evaluate(graph, [ops.edgeCasesNoReturn(x)], { "feeds": { "x": [[1, 2], [2]] } }), /The decomposition of op "edgeCasesNoReturn" must return the value it made/);
    const both = ops.add(ops.input("a", [BATCH, 1, 1]), ops.input("b", [1, BATCH, 4]));
    assert.throws(() => ops.reshape(both, [-1, 4]), /Cannot reshape \[batch, batch, 4\] to \[-1, 4\]: the batch dimension must stay, as one dimension/);
});

// Fixed gaps: bfloat16 under its layout name was a dtype beside it, which the rules that name
// bfloat16 (a plain number next to it, a precision plan's products) passed over; a default name
// could be one given by hand before it; and a typed array given as an op's attribute stayed the
// caller's, and one of no number type was refused only when the graph was saved.
test("bfloat16's layout name is bfloat16, a generated name passes over a given one, and an op's typed array is copied and checked when the node is built", () => {
    const layout = new gw.dtypes.Float({ "exponentBits": 8, "mantissaBits": 7, "infinity": true });
    assert.equal(layout.name, "bfloat16");
    assert.equal(getDType("float16_e8m7_ieee"), getDType("bfloat16"));
    const { ops } = newGraph();
    assert.equal(ops.mul(ops.input("b", [2], "float16_e8m7_ieee"), 0.25).dtype, "bfloat16");

    class EdgeNamed extends gw.layers.Layer {
        static typeName = "edgeNamed";
    }
    const names = [new EdgeNamed({ "name": "edgeNamed_1" }), new EdgeNamed(), new EdgeNamed({ "name": "edgeNamed_3" }), new EdgeNamed()].map((layer) => layer.name);
    assert.deepEqual(names, ["edgeNamed_1", "edgeNamed_2", "edgeNamed_3", "edgeNamed_4"]);

    gw.ops.define({ "name": "edgeTabled", "inputs": ["x"], "attrs": { "table": { "type": "values" } }, "args": ["table"], "shape": ([x]) => x, "dtype": ([x]) => x, "reference": ([x], attrs, output) => output.data.fill(attrs.table[0]) });
    const table = new Float32Array([1, 2]);
    const built = newGraph();
    const tabled = built.ops.edgeTabled(built.ops.input("x", [2]), table);
    table[0] = 9;
    assert.deepEqual(Array.from(tabled.node.attrs.table), [1, 2]);
    const bytes = built.ops.edgeTabled(built.ops.input("y", [2]), Buffer.from([3, 4])).node.attrs.table;
    assert.equal(bytes.constructor, Uint8Array);
    assert.deepEqual(Array.from(deserializeGraph(JSON.parse(JSON.stringify(serializeGraph(built.graph)))).nodes.at(-1).attrs.table), [3, 4]);
    assert.throws(() => built.ops.edgeTabled(built.ops.input("z", [2]), new BigInt64Array([1n])), /attribute "table" must be a typed array of numbers, not a BigInt64Array/);
});
