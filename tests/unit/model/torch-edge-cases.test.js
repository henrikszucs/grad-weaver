// Bugs fixed in the readers and writers of PyTorch's files, safetensors and the parts of files
// (src/model/torch-file/, safetensors/, src/formats/part-reader.js), each with its test.

import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { PickleCall, PickleGlobal, PicklePersistent, PickleTuple, writePickle, writeZip } from "../../../src/formats/index.js";
import { partReader } from "../../../src/formats/part-reader.js";
import { writeSafetensors } from "../../../src/model/safetensors/writer.js";

const ordered = (entries) => Object.assign(new PickleCall(new PickleGlobal("collections", "OrderedDict"), []), { entries });
const floats = (...values) => new Uint8Array(Float32Array.from(values).buffer);

// A float32 tensor record of the storage `key` of `size` elements.
function tensor(key, size, shape, stride = shape.map(() => 1)) {
    const id = new PicklePersistent(new PickleTuple(["storage", new PickleGlobal("torch", "FloatStorage"), key, "cpu", size]));
    return new PickleCall(new PickleGlobal("torch._utils", "_rebuild_tensor_v2"), [id, 0, new PickleTuple(shape), new PickleTuple(stride), false, ordered([])]);
}

const joined = (parts) => {
    const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
    parts.reduce((at, part) => (bytes.set(part, at), at + part.length), 0);
    return bytes;
};

// A file as torch.save writes it, its entries aligned to `align` bytes.
async function torchFile(value, storages, align) {
    const entries = [
        { "name": "archive/data.pkl", "bytes": writePickle(value) },
        { "name": "archive/byteorder", "bytes": new TextEncoder().encode("little") },
        ...Object.entries(storages).map(([key, bytes]) => ({ "name": `archive/data/${key}`, bytes }))
    ];
    return joined(await Array.fromAsync(writeZip(entries, align === undefined ? undefined : { align })));
}

test("the parts of a Node Buffer are read into buffers of their own, so a PyTorch file in one reads at any offset", async () => {
    const pooled = Buffer.from(new Uint8Array(32).buffer, 3, 16);
    const part = await partReader(pooled).read(1, 8, "a part");
    assert.equal(part.byteOffset, 0);
    assert.equal(part.buffer.byteLength, 8);
    // A zip whose entries are not aligned, so that the storage starts at an odd offset.
    const file = await torchFile(ordered([["w", tensor("0", 4, [4])]]), { "0": floats(1, 2, 3, 4) }, 1);
    const { tensors } = await gw.data.readTensors(Buffer.from(file));
    assert.deepEqual(Array.from(await tensors.w.data()), [1, 2, 3, 4]);
    tensors.w.dispose();
});

test("a file before PyTorch 1.6 whose list of storages lacks a tensor's is refused, not read without the tensor", async () => {
    const dict = ordered([["dense.kernel", tensor("a", 2, [2])], ["dense.bias", tensor("b", 2, [2])]]);
    const storage = (...values) => joined([new Uint8Array(BigInt64Array.of(BigInt(values.length)).buffer), floats(...values)]);
    const file = (keys) => joined([
        writePickle(0x1950a86a20f9469cfc6cn), writePickle(1001), writePickle(new Map([["little_endian", true]])), writePickle(dict), writePickle(keys),
        ...keys.map((key) => (key === "a" ? storage(5, 6) : storage(7, 8)))
    ]);
    const { tensors } = await gw.data.readTensors(file(["a", "b"]));
    assert.deepEqual(Array.from(await tensors["dense.bias"].data()), [7, 8]);
    Object.values(tensors).forEach((each) => each.dispose());
    await assert.rejects(gw.data.readTensors(file(["a"])), /The PyTorch file is damaged: it has no bytes for storage "b"/);
});

test("a view that repeats one element reads, and one larger than a reader may hold is refused before it is made", async () => {
    const file = (count) => torchFile(ordered([["w", tensor("0", 1, [count], [0])]]), { "0": floats(7) });
    const { tensors } = await gw.data.readTensors(await file(3));
    assert.deepEqual(Array.from(await tensors.w.data()), [7, 7, 7]);
    tensors.w.dispose();
    await assert.rejects(gw.data.readTensors(await file(4_000_000_000)), /tensor "w" of 4000000000 elements is a view of a storage of 1/);
});

test("a safetensors file holds a tensor named \"__proto__\", and refuses one named as its metadata", async () => {
    const header = async (key) => {
        const [start] = await Array.fromAsync(writeSafetensors([{ key, "dtype": "float32", "shape": [2], "values": async () => Float32Array.of(1, 2) }], { "format": "pt" }));
        return JSON.parse(new TextDecoder().decode(start.subarray(8)));
    };
    assert.deepEqual(Object.keys(await header("__proto__")), ["__metadata__", "__proto__"]);
    await assert.rejects(header("__metadata__"), /keeps its metadata under "__metadata__"/);
});
