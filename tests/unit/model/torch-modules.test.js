// PyTorch's files beyond state dicts (src/model/torch-file/), built here as PyTorch writes them: a
// whole module (torch.save(model)), whose class is never built, read as its state_dict() names its
// tensors and its classes listed as skipped; a TorchScript archive's modules; the format before
// PyTorch 1.6, read front to back from bytes and from a stream; and sharded checkpoints, an index
// and its shards through `files`, read and imported as one file.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { PickleCall, PickleGlobal, PicklePersistent, PickleTuple, writePickle, writeZip } from "../../../src/formats/index.js";
import { writeSafetensors } from "../../../src/model/safetensors/index.js";

const ordered = (entries) => Object.assign(new PickleCall(new PickleGlobal("collections", "OrderedDict"), []), { entries });
const bytesOf = (array) => new Uint8Array(array.buffer.slice(0));
const concat = (parts) => new Uint8Array(parts.flatMap((part) => [...part]));

// A float32 tensor of storage `key` (of `size` elements): the record torch.save writes, or with a
// sixth item of the persistent id (a view, None), as files before PyTorch 1.6 have it.
function tensor(key, size, shape = [size], legacy = false) {
    const id = ["storage", new PickleGlobal("torch", "FloatStorage"), key, "cpu", size, ...(legacy ? [null] : [])];
    return new PickleCall(new PickleGlobal("torch._utils", "_rebuild_tensor_v2"), [new PicklePersistent(new PickleTuple(id)), 0, new PickleTuple(shape), new PickleTuple(shape.map((_, axis) => shape.slice(axis + 1).reduce((a, b) => a * b, 1))), false, ordered([])]);
}

// A record of a module of class `module.name`, built with `state` (BUILD), as pickle makes one.
const moduleOf = (module, name, state) => Object.assign(new PickleCall(new PickleGlobal(module, name), []), { "state": new Map(state) });

async function zipOf(value, storages, prefix = "archive") {
    const entries = [
        ...Object.entries(storages).map(([key, values]) => ({ "name": `${prefix}/data/${key}`, "bytes": bytesOf(values) })),
        { "name": `${prefix}/data.pkl`, "bytes": writePickle(value) },
        { "name": `${prefix}/byteorder`, "bytes": new TextEncoder().encode("little") }
    ];
    const chunks = [];
    for await (const chunk of writeZip(entries)) {
        chunks.push(chunk);
    }
    return concat(chunks);
}

const read = async (source, options) => {
    const { tensors, skipped } = await gw.data.readTensors(source, options);
    const values = Object.fromEntries(await Promise.all(Object.entries(tensors).map(async ([key, each]) => [key, Array.from(await each.data())])));
    Object.values(tensors).forEach((each) => each.dispose());
    return { values, skipped };
};

test("a whole module reads as its state_dict(), its classes listed as skipped and never built", async () => {
    const linear = moduleOf("torch.nn.modules.linear", "Linear", [
        ["_parameters", ordered([["weight", tensor("1", 2)], ["bias", null]])], ["_buffers", ordered([])], ["_modules", ordered([])]
    ]);
    const net = moduleOf("__main__", "Net", [
        ["training", true],
        ["_parameters", ordered([["scale", tensor("0", 1)]])],
        ["_buffers", ordered([["steps", tensor("2", 1)], ["cache", tensor("3", 1)]])],
        ["_non_persistent_buffers_set", new PickleCall(new PickleGlobal("__builtin__", "set"), [["cache"]])],
        ["_modules", ordered([["fc", linear], ["dropout", null]])]
    ]);
    const bytes = await zipOf(net, { "0": Float32Array.of(5), "1": Float32Array.of(1, 2), "2": Float32Array.of(7), "3": Float32Array.of(9) });
    const { values, skipped } = await read(bytes);
    assert.deepEqual(values, { "scale": [5], "steps": [7], "fc.weight": [1, 2] }, "parameters, persistent buffers, then submodules");
    assert.deepEqual(skipped, ["__main__.Net", "torch.nn.modules.linear.Linear"]);
    // In a checkpoint, a module counts as a dict of its tensors.
    const { values: inside } = await read(await zipOf(new Map([["epoch", 1], ["model", net]]), { "0": Float32Array.of(5), "1": Float32Array.of(1, 2), "2": Float32Array.of(7), "3": Float32Array.of(9) }));
    assert.deepEqual(Object.keys(inside), ["scale", "steps", "fc.weight"]);
});

test("a TorchScript archive's modules read their tensors, attributes and submodules, the code never read", async () => {
    const fc = moduleOf("__torch__.torch.nn.modules.linear", "Linear", [["weight", tensor("1", 2)], ["training", true]]);
    const net = moduleOf("__torch__", "Net", [["steps", tensor("0", 1)], ["training", true], ["fc", fc]]);
    const { values, skipped } = await read(await zipOf(net, { "0": Float32Array.of(3), "1": Float32Array.of(4, 5) }));
    assert.deepEqual(values, { "steps": [3], "fc.weight": [4, 5] });
    assert.deepEqual(skipped, ["__torch__.Net", "__torch__.torch.nn.modules.linear.Linear"]);
});

// A file of the format before PyTorch 1.6: five pickles, then each storage after its count.
function legacyFile(value, storages) {
    const system = new Map([["protocol_version", 1001], ["little_endian", true], ["type_sizes", new Map([["int", 4], ["long", 4], ["short", 2]])]]);
    const parts = [writePickle(0x1950a86a20f9469cfc6cn), writePickle(1001), writePickle(system), writePickle(value), writePickle(Object.keys(storages))];
    for (const values of Object.values(storages)) {
        parts.push(bytesOf(BigInt64Array.of(BigInt(values.length))), bytesOf(values));
    }
    return concat(parts);
}

test("the format before PyTorch 1.6 reads front to back, from bytes and from a stream, passing over what is not wanted", async () => {
    const checkpoint = new Map([["model", ordered([["w", tensor("a", 2, [2], true)], ["b", tensor("c", 1, [1], true)]])], ["moments", new Map([[0, tensor("b", 3, [3], true)]])]]);
    const bytes = legacyFile(checkpoint, { "a": Float32Array.of(1, 2), "b": Float32Array.of(3, 4, 5), "c": Float32Array.of(6) });
    assert.deepEqual((await read(bytes)).values, { "w": [1, 2], "b": [6] }, "the storage of Adam's moments passed over");
    const stream = new ReadableStream({ start(controller) { for (let at = 0; at < bytes.length; at += 50) { controller.enqueue(bytes.slice(at, at + 50)); } controller.close(); } });
    assert.deepEqual((await read(stream, { "names": ["b"] })).values, { "b": [6] });
    await assert.rejects(read(bytes.slice(0, bytes.length - 2)), /ends in storage "c"; it is truncated/);
});

// A safetensors file of { key: [shape, values] }.
async function safetensorsOf(tensors) {
    const chunks = [];
    for await (const chunk of writeSafetensors(Object.entries(tensors).map(([key, [shape, values]]) => ({ key, "dtype": "float32", shape, "values": async () => Float32Array.from(values) })), {})) {
        chunks.push(chunk);
    }
    return concat(chunks);
}

test("a sharded checkpoint reads and imports as one file, its shards given by `files`", async () => {
    const shards = {
        "model-00001-of-00002.safetensors": await safetensorsOf({ "fc.kernel": [[3, 2], [1, 2, 3, 4, 5, 6]] }),
        "model-00002-of-00002.bin": await zipOf(ordered([["fc.bias", tensor("0", 2)]]), { "0": Float32Array.of(7, 8) })
    };
    const index = new TextEncoder().encode(JSON.stringify({ "metadata": { "total_size": 32 }, "weight_map": { "fc.kernel": "model-00001-of-00002.safetensors", "fc.bias": "model-00002-of-00002.bin" } }, null, 2));
    const files = async (name) => shards[name];
    const { values } = await read(index, { files });
    assert.deepEqual(values, { "fc.kernel": [1, 2, 3, 4, 5, 6], "fc.bias": [7, 8] });
    const input = new gw.layers.Input({ "shape": [3] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2, "name": "fc" }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    await model.importWeights(index, { files });
    const weights = await model.getWeights();
    assert.deepEqual(Array.from(await weights["fc/bias"].data()), [7, 8]);
    Object.values(weights).forEach((each) => each.dispose());
    await assert.rejects(model.importWeights(index), /this is the index of a checkpoint in 2 files \(model-00001-of-00002\.safetensors, model-00002-of-00002\.bin\); give \{ files: \(name\) => source \}/);
    const wrong = new TextEncoder().encode(JSON.stringify({ "weight_map": { "fc.kernel": "model-00002-of-00002.bin", "fc.bias": "model-00002-of-00002.bin" } }));
    await assert.rejects(model.importWeights(wrong, { files }), /it puts "fc\.kernel" in "model-00002-of-00002\.bin", which does not have it/);
    await assert.rejects(model.importWeights(shards["model-00001-of-00002.safetensors"], { files }), /"files" gives the shards of a sharded checkpoint's index, or an ONNX file's external data, and this is neither/);
    await model.dispose();
});
