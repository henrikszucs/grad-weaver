// Bugs fixed in the codecs of src/formats/, each with its test.

import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { test } from "node:test";
import { openHdf5 } from "../../../src/formats/hdf5/index.js";
import { writeHdf5 } from "../../../src/formats/hdf5/writer.js";
import { readNpy } from "../../../src/formats/npy.js";
import { readPickle } from "../../../src/formats/pickle/index.js";
import { openZip, zipEntries } from "../../../src/formats/zip/index.js";
import { bytesOf, DESCRIPTOR_ZIP, ZIP } from "./fixtures.js";

// A Node Buffer at an odd offset of a larger buffer, as readFileSync() gives a small file (Node
// pools them), whose slice() is a view there, not a copy.
const offset = (bytes) => {
    const larger = new Uint8Array(bytes.length + 11);
    larger.set(bytes, 3);
    return Buffer.from(larger.buffer, 3, bytes.length);
};

test("a zip archive in bytes at an offset of a larger buffer reads, by its directory and as a stream", async () => {
    for (const fixture of [ZIP, DESCRIPTOR_ZIP]) {
        const bytes = offset(bytesOf(fixture));
        const zip = await openZip(bytes);
        for (const entry of zip.entries) {
            assert.ok((await zip.read(entry)).length > 0, entry.name);
        }
        // Chunks that are views at offsets, as a Node stream gives them.
        const chunks = (async function* parts() {
            for (let at = 0; at < bytes.length; at += 9) {
                yield offset(bytes.subarray(at, at + 9));
            }
        })();
        const names = [];
        for await (const entry of zipEntries(chunks)) {
            names.push(entry.name);
        }
        assert.deepEqual(names, zip.entries.map(({ name }) => name));
    }
});

// Where `pattern` (bytes; null matches any) is in `bytes`, from `start`.
function find(bytes, pattern, start = 0) {
    for (let at = start; at + pattern.length <= bytes.length; at++) {
        if (pattern.every((byte, index) => byte === null || bytes[at + index] === byte)) {
            return at;
        }
    }
    throw new Error("pattern not found");
}
const u64 = (value) => Array.from(new Uint8Array(BigUint64Array.of(BigInt(value)).buffer));
const u32 = (value) => Array.from(new Uint8Array(Uint32Array.of(value).buffer));

// An HDF5 file of a float32 dataset /g/w of [2, 2], with `attributes` of the root and `extra`
// members of /g: what the cases below patch into files no tool writes.
const hdf5 = (attributes = {}, extra = {}) => writeHdf5({
    attributes,
    "children": { "g": { "children": { "w": { "dtype": "float32", "shape": [2, 2], "values": Float32Array.of(1, 2, 3, 4) }, ...extra } } }
});
const datasetOf = async (bytes) => (await (await openHdf5(bytes)).get("g")).get("w");

test("an HDF5 string of no bytes each is refused, however many its shape says", async () => {
    const bytes = hdf5({ "big": [1, 2] });
    // The attribute's datatype (float64) made a fixed-length string of size 0, its shape [12,000,000].
    const type = find(bytes, [0x11, 0x20, 63, 0, 8, 0, 0, 0]);
    const space = find(bytes, [1, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], type);
    bytes.set([0x13, 0x11, 0, 0, 0, 0, 0, 0], type);
    bytes.set(u64(12_000_000), space + 8);
    await assert.rejects(async () => (await openHdf5(bytes)).attributes(), /The HDF5 file is damaged: 12000000 values of 0 bytes each have 16 bytes/);
});

test("an HDF5 dataset that was never written is zeros, and one of more than the file could hold is refused", async () => {
    const layoutAt = (bytes) => find(bytes, [3, 1, null, null, null, null, null, null, null, null, ...u64(16)]);
    const unwritten = hdf5();
    unwritten.set(new Array(8).fill(0xff), layoutAt(unwritten) + 2);
    assert.deepEqual(Array.from((await (await datasetOf(unwritten)).read()).values), [0, 0, 0, 0]);
    const huge = hdf5();
    huge.set([...u64(20000), ...u64(5000)], find(huge, [1, 2, 0, 0, 0, 0, 0, 0, ...u64(2), ...u64(2)]) + 8);
    huge.set(new Array(8).fill(0xff), layoutAt(huge) + 2);
    await assert.rejects(async () => (await datasetOf(huge)).read(), /a dataset of 400000000 bytes is more than a file of \d+ bytes holds/);
});

test("an HDF5 dataset's chunks are held to what the file stores, and a chunk larger than the dataset is clipped", async () => {
    // /g/w made chunked through a B-tree node of one chunk, which is the data of a second dataset
    // "t": the chunk's `stored` bytes at `child`, its sizes `chunk`.
    const chunked = (chunk, stored, values) => {
        const node = new Uint8Array(96);
        const bytes = hdf5({}, { "t": { "dtype": "uint8", "shape": [96], "values": node }, "c": { "dtype": "uint8", "shape": [values.length], values } });
        const child = find(bytes, Array.from(values));
        node.set([0x54, 0x52, 0x45, 0x45, 1, 0, 1, 0]);
        node.fill(0xff, 8, 24);
        // The first key (the chunk's stored bytes, its mask, its origin [0, 0, 0]), then its address.
        node.set([...u32(stored), ...u32(0), ...u64(0), ...u64(0), ...u64(0), ...u64(child)], 24);
        const tree = find(bytes, new Array(96).fill(0));
        bytes.set(node, tree);
        bytes.set([3, 2, 3, ...u64(tree), ...chunk.flatMap(u32), ...u32(4)], find(bytes, [3, 1, null, null, null, null, null, null, null, null, ...u64(16)]));
        return bytes;
    };
    // A chunk of [3, 4] elements for the dataset of [2, 2]: its rows and columns past the edge dropped.
    const values = new Uint8Array(Float32Array.from({ "length": 12 }, (_, index) => index + 10).buffer);
    assert.deepEqual(Array.from((await (await datasetOf(chunked([3, 4], 48, values))).read()).values), [10, 11, 14, 15]);
    // Chunks of 8,000,000 rows of which the file stores nothing: refused at once, not walked row by row.
    await assert.rejects(async () => (await datasetOf(chunked([8_000_000, 1], 0, values))).read(), /a dataset's chunks of 32000000 bytes are more than the file holds/);
    // A chunk that says more bytes than it stores.
    await assert.rejects(async () => (await datasetOf(chunked([3, 4], 40, values))).read(), /a dataset's chunk of 48 bytes holds 40/);
});

test("an HDF5 dataset's values do not count against the limit on a file's structures", async () => {
    const values = new Float32Array(2 ** 22);
    const dataset = await (await openHdf5(writeHdf5({ "children": { "w": { "dtype": "float32", "shape": [values.length], values } } }))).get("w");
    // 140 reads of 16 MiB are more than the 2 GB of structures a file may have.
    for (let reads = 0; reads < 140; reads++) {
        await dataset.read();
    }
});

test("a pickle's long integers read whatever their length, and FLOAT takes no name of Object's", () => {
    const long = new Uint8Array(200_000).fill(0xab);
    const pickle = new Uint8Array(long.length + 8).fill(0xab);
    pickle.set([0x80, 2, 0x8b, ...u32(long.length)]);
    pickle[pickle.length - 1] = 0x2e;
    assert.equal(readPickle(pickle).value, BigInt(`0x${"ab".repeat(long.length)}`) - (1n << BigInt(8 * long.length)));
    assert.equal(readPickle(Uint8Array.of(0x80, 2, 0x8a, 2, 0x00, 0x80, 0x2e)).value, -32768);
    assert.equal(readPickle(Uint8Array.of(0x80, 2, 0x8a, 0, 0x2e)).value, 0);
    for (const text of ["constructor", "__proto__", "toString"]) {
        assert.throws(() => readPickle(new TextEncoder().encode(`F${text}\n.`)), /FLOAT is not a number/, text);
    }
});

test("a .npy file's dtype and shape are checked before anything is made of them", () => {
    const npy = (header, version = 1) => {
        const text = new TextEncoder().encode(`${header.padEnd(118)}\n`);
        const length = version === 1 ? [text.length & 0xff, text.length >> 8] : u32(text.length);
        return Uint8Array.of(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, version, 0, ...length, ...text, ...new Array(8).fill(0));
    };
    assert.deepEqual(Array.from(readNpy(npy("{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }")).values), [0, 0]);
    assert.throws(() => readNpy(npy("{'descr': '<constructor', 'fortran_order': False, 'shape': (2,), }")), /NumPy's dtype "<constructor", which is not read/);
    assert.throws(() => readNpy(npy(`{'descr': '<f4', 'fortran_order': False, 'shape': (0, ${"9".repeat(400)}), }`)), /The NumPy \.npy file is damaged: its shape is/);
    // Version 2's header length is four bytes: a file that ends in them.
    assert.throws(() => readNpy(npy("{}", 2).subarray(0, 10)), /it ends in the length of its header/);
});
