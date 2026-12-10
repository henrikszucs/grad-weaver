// Reading safetensors files (src/model/safetensors/): gw.data.readSafetensors() reads back what the
// writer writes, in every dtype; int64 becomes int32 where it fits; `names` picks tensors; and a
// damaged file is refused before anything is allocated for its tensors.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { writeSafetensors } from "../../../src/model/safetensors/index.js";
import { concatBytes } from "../../helpers/models.js";

// The bytes of a safetensors file that the writer makes of [{ key, dtype, shape, values }].
async function written(tensors, metadata = {}) {
    const chunks = [];
    for await (const chunk of writeSafetensors(tensors.map((tensor) => ({ ...tensor, "values": async () => tensor.values })), metadata)) {
        chunks.push(chunk);
    }
    return concatBytes(chunks);
}

// The bytes of a file of a given header (an object, or text) and data.
function fileOf(header, data = new Uint8Array(0)) {
    const text = new TextEncoder().encode(typeof header === "string" ? header : JSON.stringify(header));
    const bytes = new Uint8Array(8 + text.length + data.length);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(text.length), true);
    bytes.set(text, 8);
    bytes.set(data, 8 + text.length);
    return bytes;
}

// A source that gives a file's header first, and its data only when asked: `pulled` says whether
// anything was asked of the data.
function headerFirst(bytes) {
    const length = 8 + Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true));
    const source = {
        "pulled": false,
        async* [Symbol.asyncIterator]() {
            yield bytes.slice(0, length);
            source.pulled = true;
            yield bytes.slice(length);
        }
    };
    return source;
}

const freeAll = (tensors) => Object.values(tensors).forEach((tensor) => tensor.dispose());

test("readSafetensors() reads back every dtype that the writer writes, with the metadata", async () => {
    const tensors = [
        { "key": "flags", "dtype": "bool", "shape": [3], "values": Uint8Array.of(1, 0, 1) },
        { "key": "small", "dtype": "int8", "shape": [2], "values": Int8Array.of(-128, 127) },
        { "key": "short", "dtype": "int16", "shape": [2], "values": Int16Array.of(-3, 300) },
        { "key": "int", "dtype": "int32", "shape": [2, 1], "values": Int32Array.of(-7, 2 ** 31 - 1) },
        { "key": "bytes", "dtype": "uint8", "shape": [2], "values": Uint8Array.of(0, 255) },
        { "key": "words", "dtype": "uint16", "shape": [1], "values": Uint16Array.of(65535) },
        { "key": "unsigned", "dtype": "uint32", "shape": [1], "values": Uint32Array.of(2 ** 32 - 1) },
        { "key": "half", "dtype": "float16", "shape": [3], "values": Float16Array.of(1.5, -0, 65504) },
        { "key": "brain", "dtype": "bfloat16", "shape": [2], "values": Float32Array.of(1.5, -(2 ** 100)) },
        { "key": "single", "dtype": "float32", "shape": [], "values": Float32Array.of(Math.PI) },
        { "key": "double", "dtype": "float64", "shape": [2], "values": Float64Array.of(Math.E, -0) },
        { "key": "e4m3", "dtype": "fp8_e4m3", "shape": [2], "values": Float32Array.of(448, -0.5) },
        { "key": "e5m2", "dtype": "fp8_e5m2", "shape": [2], "values": Float32Array.of(57344, 0.25) },
        { "key": "empty", "dtype": "float32", "shape": [0, 4], "values": new Float32Array(0) }
    ];
    const { tensors: read, metadata } = await gw.data.readSafetensors(await written(tensors, { "format": "pt", "note": "é" }));
    assert.deepEqual(metadata, { "format": "pt", "note": "é" });
    assert.deepEqual(Object.keys(read), tensors.map(({ key }) => key));
    for (const { key, dtype, shape, values } of tensors) {
        assert.equal(read[key].dtype, dtype, key);
        assert.deepEqual(read[key].shape, shape, key);
        assert.deepEqual(Array.from(await read[key].data()), Array.from(values), key);
    }
    freeAll(read);
});

test("readSafetensors() reads int64 and uint64 as int32 and uint32 where every value fits, and refuses them otherwise", async () => {
    const data = new Uint8Array(new BigInt64Array([-(2n ** 31n), 5n, 2n ** 32n]).buffer);
    const header = {
        "fits": { "dtype": "I64", "shape": [2], "data_offsets": [0, 16] },
        "beyond": { "dtype": "U64", "shape": [1], "data_offsets": [16, 24] }
    };
    const { tensors } = await gw.data.readSafetensors(fileOf(header, data), { "names": ["fits"] });
    assert.equal(tensors.fits.dtype, "int32");
    assert.deepEqual(Array.from(await tensors.fits.data()), [-(2 ** 31), 5]);
    freeAll(tensors);
    const before = gw.memory().tensors;
    await assert.rejects(gw.data.readSafetensors(fileOf(header, data)), /Tensor "beyond" of the safetensors file has uint64 values beyond uint32/);
    assert.equal(gw.memory().tensors, before, "a read that fails leaves no tensor behind");
});

test("readSafetensors() reads the tensors `names` picks, and passes over the others", async () => {
    const bytes = await written([
        { "key": "encoder.weight", "dtype": "float32", "shape": [2], "values": Float32Array.of(1, 2) },
        { "key": "decoder.weight", "dtype": "float32", "shape": [2], "values": Float32Array.of(3, 4) }
    ]);
    const picked = await gw.data.readSafetensors(bytes, { "names": (key) => key.startsWith("decoder.") });
    assert.deepEqual(Object.keys(picked.tensors), ["decoder.weight"]);
    assert.deepEqual(Array.from(await picked.tensors["decoder.weight"].data()), [3, 4]);
    freeAll(picked.tensors);
    await assert.rejects(gw.data.readSafetensors(bytes, { "names": ["encoder.weight", "head.weight"] }), /the file has no tensor "head.weight"/);
    await assert.rejects(gw.data.readSafetensors(bytes, { "names": "encoder.weight" }), /"names" must be a function of a key/);
    await assert.rejects(gw.data.readSafetensors(bytes, { "keys": [] }), /there is no option "keys"/);
    // A dtype GradWeaver lacks is refused where it is asked for, and passed over otherwise.
    const odd = fileOf({ "scales": { "dtype": "F8_E8M0", "shape": [2], "data_offsets": [0, 2] }, "x": { "dtype": "U8", "shape": [1], "data_offsets": [2, 3] } }, Uint8Array.of(1, 2, 3));
    await assert.rejects(gw.data.readSafetensors(odd), /Tensor "scales" of the safetensors file has dtype F8_E8M0, which GradWeaver does not have/);
    const { tensors } = await gw.data.readSafetensors(odd, { "names": ["x"] });
    assert.deepEqual(Array.from(await tensors.x.data()), [3]);
    freeAll(tensors);
});

test("a damaged safetensors file is refused, before anything is read of its tensors where its header is wrong", async () => {
    const tensor = (dtype, shape, begin, end) => ({ dtype, shape, "data_offsets": [begin, end] });
    const data = new Uint8Array(16);
    const headers = [
        ["[1, 2]", /its header is not an object/],
        ["{\"a\": ", /its header is not JSON/],
        [{ "__metadata__": { "n": 1 } }, /its __metadata__ is not an object of strings/],
        [{ "a": tensor("F33", [1], 0, 4) }, /tensor "a" has an unknown dtype, F33/],
        [{ "a": tensor("F32", [-1], 0, 4) }, /tensor "a" has an invalid shape/],
        [{ "a": tensor("F32", [2], 8, 4) }, /tensor "a" has invalid data_offsets/],
        [{ "a": tensor("F32", [3], 0, 8) }, /tensor "a" does not take the bytes its dtype and shape need/],
        [{ "a": tensor("F32", [2], 0, 8), "b": tensor("F32", [2], 4, 12) }, /the bytes of tensor "b" overlap another's/],
        [{ "a": tensor("F32", [1], 0, 4), "b": tensor("F32", [2], 8, 16) }, /the bytes of tensor "b" do not follow the last tensor's/],
        [{ "a": tensor("F32", [2], 4, 12) }, /the bytes of tensor "a" do not follow the last tensor's/],
        [{ "a": "F32" }, /tensor "a" is not described by an object/]
    ];
    for (const [header, message] of headers) {
        const source = headerFirst(fileOf(header, data));
        await assert.rejects(gw.data.readSafetensors(source), message, String(message));
        assert.equal(source.pulled, false, `${message}: nothing of the tensors is read`);
    }
    const huge = new Uint8Array(16);
    new DataView(huge.buffer).setBigUint64(0, 2n ** 40n, true);
    await assert.rejects(gw.data.readSafetensors(huge), /its header would be 1099511627776 bytes long/);
    const whole = fileOf({ "a": tensor("F32", [4], 0, 16) }, data);
    await assert.rejects(gw.data.readSafetensors(whole.slice(0, 4)), /The safetensors file ends in its first bytes; it is truncated/);
    await assert.rejects(gw.data.readSafetensors(whole.slice(0, 20)), /The safetensors file ends in its header; it is truncated/);
    await assert.rejects(gw.data.readSafetensors(whole.slice(0, whole.length - 1)), /ends in the bytes of tensor "a"; it is truncated/);
    await assert.rejects(gw.data.readSafetensors(concatBytesOf(whole, Uint8Array.of(0))), /The safetensors file is damaged: it goes on after its last tensor/);
    await assert.rejects(gw.data.readSafetensors("file.safetensors"), /A safetensors file is read from a Uint8Array/);
});

const concatBytesOf = (...parts) => concatBytes(parts);
