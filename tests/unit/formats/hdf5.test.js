// The HDF5 reader (src/formats/hdf5/) on files h5py and Keras wrote (hdf5-fixtures.js): h5py's
// defaults (superblock 0, symbol-table groups and their B-trees of several levels, a user block,
// chunks through gzip, shuffle and fletcher32 with edge chunks, big-endian integers, float16,
// booleans, int64, fixed and variable-length strings, a scalar, an empty and an unwritten
// dataset), libver "latest" (superblock 3, version 2 headers, link messages), Keras's .weights.h5
// and legacy .h5; read from a Uint8Array and a Blob; and damaged files refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import { openHdf5 } from "../../../src/formats/hdf5/index.js";
import { EARLIEST, KERAS_LEGACY, KERAS_WEIGHTS, LATEST } from "./hdf5-fixtures.js";

const bytesOf = (text) => Uint8Array.from(atob(text), (character) => character.charCodeAt(0));
const read = async (root, path) => (await root.get(path)).read();

test("h5py's defaults: chunks through their filters, every datatype it writes, a deep group, a user block", async () => {
    for (const source of [bytesOf(EARLIEST), new Blob([bytesOf(EARLIEST)])]) {
        const root = await openHdf5(source);
        const attributes = await root.attributes();
        assert.deepEqual(attributes.title, { "shape": [], "dtype": "string", "values": ["earliest"] });
        assert.deepEqual(attributes.fixed.values, ["fixed text"]);
        assert.deepEqual([...attributes.numbers.values], [0, 1, 2]);
        const chunked = await read(root, "chunked");
        assert.deepEqual(chunked.shape, [10, 7]);
        assert.deepEqual([...chunked.values], Array.from({ "length": 70 }, (_, index) => index / 4));
        assert.deepEqual([...(await read(root, "big")).values], [-2, -1, 0, 1, 2, 3]);
        assert.deepEqual([...(await read(root, "half")).values], [0.5, -2, 65504, Infinity]);
        assert.deepEqual(await read(root, "flags"), { "shape": [3], "dtype": "bool", "values": Uint8Array.of(1, 0, 1) });
        assert.deepEqual([...(await read(root, "long")).values], [2n ** 40n, -3n]);
        assert.deepEqual((await read(root, "names")).values, ["ab", "cde"]);
        assert.deepEqual((await read(root, "words")).values, ["one", "zwei"]);
        assert.deepEqual(await read(root, "scalar"), { "shape": [], "dtype": "float64", "values": Float64Array.of(2.5) });
        assert.deepEqual((await read(root, "empty")).shape, [0, 3]);
        assert.deepEqual([...(await read(root, "unwritten")).values], [0, 0, 0, 0]);
        const many = await root.get("many");
        assert.equal((await many.members()).size, 40);
        assert.deepEqual([...(await read(root, "many/member37")).values], [37]);
        assert.equal(await root.get("nothing/here"), null);
    }
});

test("libver \"latest\": superblock 3, version 2 object headers, groups of link messages", async () => {
    const root = await openHdf5(bytesOf(LATEST));
    assert.deepEqual((await root.attributes()).title.values, ["latest"]);
    const inner = await root.get("outer/inner");
    assert.deepEqual([...(await inner.attributes()).count.values], [7]);
    assert.deepEqual([...(await read(root, "outer/inner/values")).values], Array.from({ "length": 12 }, (_, index) => index - 5.5));
    assert.deepEqual((await read(root, "words")).values, ["α", "beta"]);
});

test("Keras's files: .weights.h5 and the legacy .h5 with its configuration", async () => {
    const weights = await openHdf5(bytesOf(KERAS_WEIGHTS));
    assert.deepEqual((await (await weights.get("layers/dense/vars")).attributes()).name.values, ["hidden"]);
    const kernel = await read(weights, "layers/dense/vars/0");
    assert.deepEqual([kernel.dtype, kernel.shape], ["float32", [4, 3]]);
    assert.deepEqual([...(await read(weights, "optimizer/vars/0")).values], [0n]);
    const legacy = await openHdf5(bytesOf(KERAS_LEGACY));
    const attributes = await legacy.attributes();
    assert.equal(JSON.parse(attributes.model_config.values[0]).class_name, "Functional");
    assert.deepEqual((await (await legacy.get("model_weights")).attributes()).layer_names.values, ["x", "hidden", "out"]);
    assert.deepEqual([...(await read(legacy, "model_weights/hidden/hidden/kernel")).values], [...kernel.values]);
});

test("a file that is not HDF5, or is cut short, is refused", async () => {
    await assert.rejects(openHdf5(new TextEncoder().encode("not an HDF5 file at all")), /The HDF5 file is damaged: it has no superblock/);
    const cut = bytesOf(EARLIEST).subarray(0, 1200);
    await assert.rejects(async () => {
        const root = await openHdf5(cut);
        await read(root, "chunked");
    }, /truncated|damaged/);
});

test("the writer: what it writes reads back, deep groups and empty ones, attributes, every dtype it takes", async () => {
    const { writeHdf5 } = await import("../../../src/formats/hdf5/writer.js");
    const children = Object.fromEntries(Array.from({ "length": 300 }, (_, index) => [`m${index}`, { "dtype": "uint16", "shape": [1], "values": Uint16Array.of(index) }]));
    const bytes = writeHdf5({
        "attributes": { "title": "written", "numbers": [1.5, -2] },
        "children": {
            "many": { children },
            "empty": { "children": {} },
            "values": {
                "attributes": { "name": "α" },
                "children": {
                    "f16": { "dtype": "float16", "shape": [2], "values": Uint16Array.of(0x3c00, 0xc000) },
                    "f32": { "dtype": "float32", "shape": [2, 2], "values": Float32Array.of(1, -2, 3.5, 0) },
                    "f64": { "dtype": "float64", "shape": [], "values": Float64Array.of(Math.PI) },
                    "i8": { "dtype": "int8", "shape": [2], "values": Int8Array.of(-128, 127) },
                    "i64": { "dtype": "int64", "shape": [1], "values": BigInt64Array.of(-(2n ** 40n)) },
                    "none": { "dtype": "float32", "shape": [0, 3], "values": new Float32Array(0) }
                }
            }
        }
    });
    const root = await openHdf5(bytes);
    const attributes = await root.attributes();
    assert.deepEqual(attributes.title.values, ["written"]);
    assert.deepEqual([...attributes.numbers.values], [1.5, -2]);
    assert.equal((await (await root.get("many")).members()).size, 300);
    assert.deepEqual([...(await read(root, "many/m257")).values], [257]);
    assert.equal((await (await root.get("empty")).members()).size, 0);
    assert.deepEqual((await (await root.get("values")).attributes()).name.values, ["α"]);
    assert.deepEqual([...(await read(root, "values/f16")).values], [1, -2]);
    assert.deepEqual(await read(root, "values/f32"), { "shape": [2, 2], "dtype": "float32", "values": Float32Array.of(1, -2, 3.5, 0) });
    assert.deepEqual([...(await read(root, "values/f64")).values], [Math.PI]);
    assert.deepEqual([...(await read(root, "values/i8")).values], [-128, 127]);
    assert.deepEqual([...(await read(root, "values/i64")).values], [-(2n ** 40n)]);
    assert.deepEqual((await read(root, "values/none")).shape, [0, 3]);
});
