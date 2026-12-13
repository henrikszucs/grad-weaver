// PyTorch's files (src/model/torch-file/), built here as torch.save() writes them (a zip of
// data.pkl, its storages and byteorder, through src/formats/'s writers): a state dict of every dtype,
// views and storages shared by several tensors, a checkpoint and its `key`, big-endian bytes, the
// _rebuild_tensor_v3 records of the newer dtypes; read by readTensors() from bytes, a Blob and a
// stream, and by importWeights() in GradWeaver's layout and PyTorch's; and what is refused.
// tests/reference/pytorch-files.test.js reads files that PyTorch itself writes.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { PickleCall, PickleGlobal, PicklePersistent, PickleTuple, writePickle, writeZip } from "../../../src/formats/index.js";

const L = gw.layers;
const ordered = (entries) => Object.assign(new PickleCall(new PickleGlobal("collections", "OrderedDict"), []), { entries });

// A tensor record of a storage: `storage` { key, type ("FloatStorage", or a dtype for v3), size }.
function tensor({ key, type, size, v3 = false }, offset, shape, stride = shape.map((_, axis) => shape.slice(axis + 1).reduce((a, b) => a * b, 1))) {
    const id = new PicklePersistent(new PickleTuple(["storage", v3 ? new PickleGlobal("torch.storage", "UntypedStorage") : new PickleGlobal("torch", type), key, "cpu", size]));
    const args = [id, offset, new PickleTuple(shape), new PickleTuple(stride), false, ordered([])];
    return new PickleCall(new PickleGlobal("torch._utils", v3 ? "_rebuild_tensor_v3" : "_rebuild_tensor_v2"), v3 ? [...args, new PickleGlobal("torch", type)] : args);
}

// A file as torch.save writes it: `value` pickled, `storages` { key: bytes }, and a byteorder.
async function torchFile(value, storages, byteorder = "little") {
    const entries = [
        { "name": "archive/data.pkl", "bytes": writePickle(value) },
        { "name": "archive/byteorder", "bytes": new TextEncoder().encode(byteorder) },
        ...Object.entries(storages).map(([key, bytes]) => ({ "name": `archive/data/${key}`, bytes })),
        { "name": "archive/version", "bytes": new TextEncoder().encode("3\n") }
    ];
    const chunks = [];
    for await (const chunk of writeZip(entries)) {
        chunks.push(chunk);
    }
    return new Uint8Array(chunks.flatMap((chunk) => [...chunk]));
}

const bytesOf = (array) => new Uint8Array(array.buffer.slice(0));
const valuesOf = async (tensors) => Object.fromEntries(await Promise.all(Object.entries(tensors).map(async ([key, each]) => [key, [each.dtype, each.shape, Array.from(await each.data())]])));
const freeAll = (tensors) => Object.values(tensors).forEach((each) => each.dispose());

// A state dict of every dtype read here, a view and a storage shared by two tensors.
async function everyDType(byteorder = "little") {
    const float = Float32Array.from({ "length": 12 }, (_, index) => index / 4);
    const storages = {
        "0": float,
        "1": BigInt64Array.of(-3n, 4n),
        "2": Uint8Array.of(1, 0, 1),
        "3": Uint16Array.of(15360, 49152),
        "4": Int8Array.of(-128, 127),
        "5": Uint16Array.of(0x3f80, 0xc040),
        "6": Uint16Array.of(65535, 1)
    };
    const sd = ordered([
        ["fc.weight", tensor({ "key": "0", "type": "FloatStorage", "size": 12 }, 0, [3, 4])],
        ["fc.view", tensor({ "key": "0", "type": "FloatStorage", "size": 12 }, 1, [2, 2], [4, 2])],
        ["steps", tensor({ "key": "1", "type": "LongStorage", "size": 2 }, 0, [2])],
        ["mask", tensor({ "key": "2", "type": "BoolStorage", "size": 3 }, 0, [3])],
        ["half", tensor({ "key": "3", "type": "HalfStorage", "size": 2 }, 0, [2])],
        ["small", tensor({ "key": "4", "type": "CharStorage", "size": 2 }, 0, [2])],
        ["brain", tensor({ "key": "5", "type": "BFloat16Storage", "size": 2 }, 0, [2])],
        ["words", tensor({ "key": "6", "type": "uint16", "size": 4, "v3": true }, 0, [2])]
    ]);
    const files = Object.fromEntries(Object.entries(storages).map(([key, array]) => {
        const bytes = bytesOf(array);
        if (byteorder === "big" && array.BYTES_PER_ELEMENT > 1) {
            const width = array.BYTES_PER_ELEMENT;
            for (let at = 0; at < bytes.length; at += width) {
                bytes.subarray(at, at + width).reverse();
            }
        }
        return [key, bytes];
    }));
    return torchFile(sd, files, byteorder);
}

const EXPECTED = {
    "fc.weight": ["float32", [3, 4], Array.from({ "length": 12 }, (_, index) => index / 4)],
    "fc.view": ["float32", [2, 2], [0.25, 0.75, 1.25, 1.75]],
    "steps": ["int32", [2], [-3, 4]],
    "mask": ["bool", [3], [1, 0, 1]],
    "half": ["float16", [2], [1, -2]],
    "small": ["int8", [2], [-128, 127]],
    "brain": ["bfloat16", [2], [1, -3]],
    "words": ["uint16", [2], [65535, 1]]
};

test("a state dict of every dtype reads as PyTorch wrote it, views and shared storages too, little- and big-endian", async () => {
    for (const byteorder of ["little", "big"]) {
        const bytes = await everyDType(byteorder);
        const file = await gw.data.readTensors(bytes);
        assert.deepEqual(await valuesOf(file.tensors), EXPECTED, byteorder);
        assert.deepEqual([file.metadata, file.skipped], [{}, []]);
        freeAll(file.tensors);
    }
    const bytes = await everyDType();
    for (const source of [new Blob([bytes]), new ReadableStream({ start(controller) { controller.enqueue(bytes.slice(0, 100)); controller.enqueue(bytes.slice(100)); controller.close(); } })]) {
        const { tensors } = await gw.data.readTensors(source, { "names": ["fc.view"] });
        assert.deepEqual(await valuesOf(tensors), { "fc.view": EXPECTED["fc.view"] });
        freeAll(tensors);
    }
});

test("a checkpoint's state dict is the one dict of tensors, or the one `key` names", async () => {
    const weight = (key) => tensor({ key, "type": "FloatStorage", "size": 2 }, 0, [2]);
    const checkpoint = new Map([["epoch", 3], ["model", ordered([["w", weight("0")]])], ["optimizer", new Map([["state", new Map([["moments", new Map([["m", weight("1")]])]])]])]]);
    const bytes = await torchFile(checkpoint, { "0": bytesOf(Float32Array.of(1, 2)), "1": bytesOf(Float32Array.of(3, 4)) });
    await assert.rejects(gw.data.readTensors(bytes), /The PyTorch file holds tensors in several dicts: "model", "optimizer\.state\.moments"\. Say which with \{ key \}, such as \{ key: "model" \}/);
    const { tensors } = await gw.data.readTensors(bytes, { "key": "optimizer.state.moments" });
    assert.deepEqual(await valuesOf(tensors), { "m": ["float32", [2], [3, 4]] });
    freeAll(tensors);
    await assert.rejects(gw.data.readTensors(bytes, { "key": "encoder" }), /no dict of tensors at "encoder"; it has "model", "optimizer\.state\.moments"/);
    const lone = await torchFile(new Map([["epoch", 3], ["state_dict", ordered([["w", weight("0")]])]]), { "0": bytesOf(Float32Array.of(5, 6)) });
    const read = await gw.data.readTensors(lone);
    assert.deepEqual(await valuesOf(read.tensors), { "w": ["float32", [2], [5, 6]] }, "the one dict of tensors, without a key");
    freeAll(read.tensors);
    await assert.rejects(gw.data.readTensors(await torchFile(new Map([["epoch", 3]]), {})), /holds no dict of tensors/);
    await assert.rejects(gw.data.readTensors(await everyDType(), { "key": "model" }), /no dict of tensors at "model"; it has the file itself/);
});

test("importWeights() reads a PyTorch file in GradWeaver's layout, or PyTorch's, and says when the other fits", async () => {
    const make = () => {
        const input = new L.Input({ "shape": [3] });
        return gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 2, "name": "fc" }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    };
    const model = await make();
    // nn.Linear(3, 2): weight [2, 3] (out, in), bias [2].
    const torchLayout = await torchFile(ordered([
        ["fc.weight", tensor({ "key": "0", "type": "FloatStorage", "size": 6 }, 0, [2, 3])],
        ["fc.bias", tensor({ "key": "1", "type": "FloatStorage", "size": 2 }, 0, [2])]
    ]), { "0": bytesOf(Float32Array.of(1, 2, 3, 4, 5, 6)), "1": bytesOf(Float32Array.of(7, 8)) });
    await assert.rejects(model.importWeights(torchLayout), /The file fits PyTorch's layout: pass \{ layout: "pytorch" \}/);
    await model.importWeights(torchLayout, { "layout": "pytorch" });
    const weights = await model.getWeights();
    assert.deepEqual(Array.from(await weights["fc/kernel"].data()), [1, 4, 2, 5, 3, 6], "transposed into [in, out]");
    freeAll(weights);
    const ours = await torchFile(ordered([
        ["fc.kernel", tensor({ "key": "0", "type": "FloatStorage", "size": 6 }, 0, [3, 2])],
        ["fc.bias", tensor({ "key": "1", "type": "FloatStorage", "size": 2 }, 0, [2])]
    ]), { "0": bytesOf(Float32Array.of(1, 2, 3, 4, 5, 6)), "1": bytesOf(Float32Array.of(7, 8)) });
    await model.importWeights(ours);
    assert.deepEqual(Array.from(await (await model.getWeights({ "names": ["fc/kernel"] }))["fc/kernel"].data()), [1, 2, 3, 4, 5, 6]);
    await assert.rejects(model.importWeights(ours, { "key": 3 }), /"key" must be a string/);
    await assert.rejects(model.importWeights(ours, { "key": "model" }), /no dict of tensors at "model"/);
    await model.dispose();
});

test("what a PyTorch file holds that GradWeaver cannot read is refused where it is read, saying why", async () => {
    const wide = await torchFile(ordered([["big", tensor({ "key": "0", "type": "LongStorage", "size": 1 }, 0, [1])], ["ok", tensor({ "key": "1", "type": "FloatStorage", "size": 1 }, 0, [1])]]), { "0": bytesOf(BigInt64Array.of(2n ** 40n)), "1": bytesOf(Float32Array.of(1)) });
    await assert.rejects(gw.data.readTensors(wide), /Tensor "big" of the PyTorch file has int64 values beyond int32/);
    const { tensors } = await gw.data.readTensors(wide, { "names": ["ok"] });
    freeAll(tensors);
    const complex = await torchFile(ordered([["c", tensor({ "key": "0", "type": "ComplexFloatStorage", "size": 1 }, 0, [1])]]), { "0": new Uint8Array(8) });
    await assert.rejects(gw.data.readTensors(complex), /Tensor "c" of the PyTorch file is of torch\.ComplexFloatStorage, which GradWeaver does not have/);
    const cases = [
        [ordered([["w", tensor({ "key": "9", "type": "FloatStorage", "size": 1 }, 0, [1])]]), {}, /it has no bytes for storage "9"/],
        [ordered([["w", tensor({ "key": "0", "type": "FloatStorage", "size": 2 }, 1, [2])]]), { "0": new Uint8Array(8) }, /tensor "w" reaches past its storage/],
        [ordered([["w", tensor({ "key": "0", "type": "FloatStorage", "size": 3 }, 0, [2])]]), { "0": new Uint8Array(8) }, /storage "0" does not have the bytes its record says/],
        [ordered([["w", new PickleCall(new PickleGlobal("torch._utils", "_rebuild_tensor_v2"), [new PicklePersistent("nonsense"), 0, new PickleTuple([1]), new PickleTuple([1])])]]), {}, /a tensor's storage is not named as torch\.save names one/]
    ];
    for (const [value, storages, message] of cases) {
        await assert.rejects(gw.data.readTensors(await torchFile(value, storages)), message, String(message));
    }
    await assert.rejects(gw.data.readTensors(await torchFile(ordered([]), {}, "middle")), /its byteorder is "middle"/);
});
