// The zip reader and writer (src/formats/zip/): what Python's zipfile writes (stored, deflated, data
// descriptors, ZIP64) read by the directory from bytes and a Blob and front to back from a stream;
// truncated, overlapping and lying archives refused (a zip bomb past the limit, an entry that
// inflates past its declared size, a wrong CRC-32); and the writer's archives, 64-byte aligned and
// with ZIP64 records past 65,535 entries, read back.

import assert from "node:assert/strict";
import { test } from "node:test";
import { crc32, openZip, writeZip, zipEntries } from "../../../src/formats/zip/index.js";
import { bytesOf, DESCRIPTOR_ZIP, ZIP, ZIP64 } from "./fixtures.js";

const text = (bytes) => new TextDecoder().decode(bytes);

// A stream of `bytes` in chunks of `size`.
const streamOf = (bytes, size = 7) => new ReadableStream({
    start(controller) {
        for (let at = 0; at < bytes.length; at += size) {
            controller.enqueue(bytes.slice(at, at + size));
        }
        controller.close();
    }
});

// Every entry of a source, read front to back: { name: text }.
async function streamed(source) {
    const result = {};
    for await (const entry of zipEntries(source)) {
        result[entry.name] = text(await entry.read());
    }
    return result;
}

async function archive(entries, options) {
    const chunks = [];
    for await (const chunk of writeZip(entries, options)) {
        chunks.push(chunk);
    }
    return new Uint8Array(chunks.flatMap((chunk) => [...chunk]));
}

const view = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
// Where the central directory starts and its entries, from the end record (archives of the writer).
const directoryOf = (bytes) => view(bytes).getUint32(bytes.length - 22 + 16, true);

test("what Python's zipfile writes reads by the directory and front to back, stored and deflated", async () => {
    const bytes = bytesOf(ZIP);
    const expected = { "archive/data.pkl": "stored bytes ".repeat(3), "archive/data/0": "deflated ".repeat(50) };
    for (const source of [bytes, new Blob([bytes])]) {
        const zip = await openZip(source);
        assert.deepEqual(zip.entries.map(({ name, method }) => [name, method]), [["archive/data.pkl", 0], ["archive/data/0", 8]]);
        assert.equal(text(await zip.read(zip.find("archive/data/0"))), expected["archive/data/0"]);
        assert.equal(zip.find("nothing"), null);
    }
    assert.deepEqual(await streamed(streamOf(bytes)), expected);
    assert.deepEqual(await streamed(bytes), expected);
    // An entry not read is passed over.
    const names = [];
    for await (const entry of zipEntries(streamOf(bytes))) {
        names.push(entry.name);
    }
    assert.deepEqual(names, Object.keys(expected));
});

test("entries with data descriptors read by the directory; a stream of them is read whole first", async () => {
    const bytes = bytesOf(DESCRIPTOR_ZIP);
    const expected = { "a.txt": "first ".repeat(20), "b.txt": "second ".repeat(20) };
    assert.deepEqual(await streamed(bytes), expected);
    assert.deepEqual(await streamed(streamOf(bytes)), expected);
    // A later entry with a descriptor, after one without, cannot be read from a stream.
    const first = await archive([{ "name": "plain", "bytes": Uint8Array.of(1) }], { "align": 1 });
    const local = bytes.subarray(0, view(bytes).getUint32(bytes.length - 22 + 16, true));
    const mixed = new Uint8Array([...first.subarray(0, directoryOf(first)), ...local, ...first.subarray(directoryOf(first))]);
    await assert.rejects(streamed(streamOf(mixed)), /entry "a\.txt" of the zip archive gives its sizes after its data, which a stream is not read by; give a Blob or a Uint8Array/);
});

test("ZIP64 records read, from Python's archive and from the writer's past 65,535 entries", async () => {
    const zip = await openZip(bytesOf(ZIP64));
    assert.equal(text(await zip.read(zip.entries[0])), "z".repeat(100));
    assert.deepEqual(await streamed(streamOf(bytesOf(ZIP64))), { "big.bin": "z".repeat(100) });
    const many = await archive(Array.from({ "length": 65536 }, (_, index) => ({ "name": `e${index}`, "bytes": Uint8Array.of(index & 0xff) })), { "align": 1 });
    const read = await openZip(many);
    assert.equal(read.entries.length, 65536);
    assert.deepEqual(await read.read(read.find("e65535")), Uint8Array.of(0xff));
});

test("the writer's archive reads back, every entry's data 64-byte aligned, the same bytes every time", async () => {
    const entries = [
        { "name": "archive/data.pkl", "bytes": Uint8Array.of(0x80, 2, 0x4e, 0x2e) },
        { "name": "archive/data/0", "bytes": async () => new Uint8Array(1000).map((_, index) => index % 251) },
        { "name": "archive/naïve", "bytes": new Uint8Array(0) }
    ];
    const bytes = await archive(entries);
    assert.deepEqual(bytes, await archive(entries), "reproducible");
    const zip = await openZip(bytes);
    assert.deepEqual(zip.entries.map(({ name }) => name), ["archive/data.pkl", "archive/data/0", "archive/naïve"]);
    assert.deepEqual(await zip.read(zip.entries[1]), new Uint8Array(1000).map((_, index) => index % 251));
    // Each entry's data starts at a multiple of 64: after its local header, name and padding field.
    let at = 0;
    for (const entry of zip.entries) {
        const length = 30 + view(bytes).getUint16(at + 26, true) + view(bytes).getUint16(at + 28, true);
        assert.equal((at + length) % 64, 0, `${entry.name} is aligned`);
        at += length + entry.compressedSize;
    }
    assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926, "the check value of CRC-32");
});

test("truncated, overlapping and lying archives are refused, saying why", async () => {
    const good = await archive([{ "name": "a", "bytes": new TextEncoder().encode("a".repeat(100)) }, { "name": "b", "bytes": Uint8Array.of(2) }], { "align": 1 });
    const directory = directoryOf(good);
    const changed = (change) => {
        const copy = good.slice();
        change(view(copy), copy);
        return copy;
    };
    const secondEntry = directory + 46 + 1;
    const cases = [
        [good.slice(0, good.length - 5), /has no end of central directory record/],
        [good.slice(0, 10), /ends before its end records; it is truncated/],
        [changed((data) => data.setUint32(secondEntry + 42, 10, true)), /entry "a" overlaps the next one, or the directory/],
        [changed((data) => data.setUint32(good.length - 22 + 12, 200_000_000, true)), /its directory would be 200000000 bytes long/],
        [changed((data) => data.setUint32(good.length - 22 + 16, 3, true)), /its directory ends before entry 1 of 2/],
        [changed((data) => data.setUint32(good.length - 22 + 16, directory + 10, true)), /its directory does not fit where its end records say it is/],
        [changed((data, copy) => copy.set([0x61], secondEntry + 46)), /it has two entries named "a"/]
    ];
    for (const [bytes, message] of cases) {
        await assert.rejects(openZip(bytes), message, String(message));
    }
    const reads = [
        [changed((data) => data.setUint32(directory + 24, 2 ** 31 + 1, true)), /is 2147483649 bytes, more than an entry read at once may be/],
        [changed((data) => data.setUint16(directory + 8, 1, true)), /entry "a" of the zip archive is encrypted/],
        [changed((data) => data.setUint16(directory + 10, 12, true)), /compressed with method 12; stored and deflated entries are read/],
        [changed((data, copy) => (copy[40] ^= 1)), /entry "a" does not have the CRC-32 its header gives/]
    ];
    for (const [bytes, message] of reads) {
        const zip = await openZip(bytes);
        await assert.rejects(zip.read(zip.entries[0]), message, String(message));
    }
    await assert.rejects(streamed(streamOf(good.slice(0, 60))), /it is truncated/);
});

test("a deflated entry that inflates past, or short of, its declared size is refused", async () => {
    const bytes = bytesOf(ZIP);
    const zip = await openZip(bytes);
    const deflated = zip.find("archive/data/0");
    // Its declared size, in its directory entry, made smaller and larger.
    const directory = view(bytes).getUint32(bytes.length - 22 + 16, true);
    const entryAt = directory + 46 + "archive/data.pkl".length;
    for (const [size, message] of [[100, /inflates past its declared size of 100 bytes/], [deflated.size + 10, /inflates to 450 bytes, not its declared 460/]]) {
        const copy = bytes.slice();
        view(copy).setUint32(entryAt + 24, size, true);
        const lying = await openZip(copy);
        await assert.rejects(lying.read(lying.find("archive/data/0")), message);
    }
});
