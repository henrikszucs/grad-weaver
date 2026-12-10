// The datasets' code (datasets/) without the downloads: the file readers on small made-up files,
// and that every dataset names its files, hashes, license and citation, and has a loader. What
// needs the downloaded files is in tests/datasets/datasets.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { deflateRawSync } from "node:zlib";
import { DATASETS, LOADERS } from "../../../datasets/index.mjs";
import { readIdx, readRows, readTar, readZip } from "../../../datasets/readers.mjs";

// --- Readers ----------------------------------------------------------------------------------

test("readIdx reads the shape and the values, and refuses damaged files", () => {
    const bytes = Uint8Array.from([0, 0, 8, 2, 0, 0, 0, 2, 0, 0, 0, 3, 1, 2, 3, 4, 5, 6]);
    const { shape, values } = readIdx(bytes);
    assert.deepEqual(shape, [2, 3]);
    assert.deepEqual(Array.from(values), [1, 2, 3, 4, 5, 6]);
    assert.throws(() => readIdx(Uint8Array.from([0, 0, 13, 1, 0, 0, 0, 1, 0, 0, 0, 0])), /not an IDX file of unsigned bytes/);
    assert.throws(() => readIdx(bytes.subarray(0, 15)), /should hold 6 values/);
});

// A .tar archive with these entries ([name, contents or null for a folder]).
function tarOf(entries) {
    const blocks = [];
    for (const [name, contents] of entries) {
        const header = new Uint8Array(512);
        header.set(new TextEncoder().encode(name), 0);
        const size = contents ? contents.length : 0;
        header.set(new TextEncoder().encode(`${size.toString(8).padStart(11, "0")}\0`), 124);
        header[156] = contents ? 0x30 : 0x35;
        blocks.push(header);
        if (contents) {
            const padded = new Uint8Array(Math.ceil(size / 512) * 512);
            padded.set(contents);
            blocks.push(padded);
        }
    }
    blocks.push(new Uint8Array(1024));
    const bytes = new Uint8Array(blocks.reduce((sum, block) => sum + block.length, 0));
    let offset = 0;
    for (const block of blocks) {
        bytes.set(block, offset);
        offset += block.length;
    }
    return bytes;
}

test("readTar finds every file, skips folders, and refuses damaged archives", () => {
    const long = Uint8Array.from({ "length": 700 }, (_, index) => index % 251);
    const files = readTar(tarOf([["data/", null], ["data/a.txt", new TextEncoder().encode("hello")], ["data/b.bin", long]]));
    assert.deepEqual([...files.keys()], ["data/a.txt", "data/b.bin"]);
    assert.equal(new TextDecoder().decode(files.get("data/a.txt")), "hello");
    assert.deepEqual(files.get("data/b.bin"), long);
    assert.throws(() => readTar(tarOf([["data/b.bin", long]]).subarray(0, 900)), /damaged at "data\/b.bin"/);
});

// A .zip archive with these files ([name, contents, deflate?]).
function zipOf(entries) {
    const encoder = new TextEncoder();
    const locals = [];
    const centrals = [];
    let offset = 0;
    for (const [name, contents, deflate] of entries) {
        const nameBytes = encoder.encode(name);
        const data = deflate ? new Uint8Array(deflateRawSync(contents)) : contents;
        const local = new Uint8Array(30 + nameBytes.length + data.length);
        const view = new DataView(local.buffer);
        view.setUint32(0, 0x04034b50, true);
        view.setUint16(8, deflate ? 8 : 0, true);
        view.setUint32(18, data.length, true);
        view.setUint32(22, contents.length, true);
        view.setUint16(26, nameBytes.length, true);
        local.set(nameBytes, 30);
        local.set(data, 30 + nameBytes.length);
        const central = new Uint8Array(46 + nameBytes.length);
        const centralView = new DataView(central.buffer);
        centralView.setUint32(0, 0x02014b50, true);
        centralView.setUint16(10, deflate ? 8 : 0, true);
        centralView.setUint32(20, data.length, true);
        centralView.setUint32(24, contents.length, true);
        centralView.setUint16(28, nameBytes.length, true);
        centralView.setUint32(42, offset, true);
        central.set(nameBytes, 46);
        locals.push(local);
        centrals.push(central);
        offset += local.length;
    }
    const directorySize = centrals.reduce((sum, central) => sum + central.length, 0);
    const end = new Uint8Array(22);
    const endView = new DataView(end.buffer);
    endView.setUint32(0, 0x06054b50, true);
    endView.setUint16(8, entries.length, true);
    endView.setUint16(10, entries.length, true);
    endView.setUint32(12, directorySize, true);
    endView.setUint32(16, offset, true);
    const parts = [...locals, ...centrals, end];
    const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
    let position = 0;
    for (const part of parts) {
        bytes.set(part, position);
        position += part.length;
    }
    return bytes;
}

test("readZip reads stored and deflated files, and refuses what is not a .zip archive", () => {
    const text = new TextEncoder().encode("spam\tWIN a prize\nham\tsee you later\n".repeat(20));
    const files = readZip(zipOf([["readme", new TextEncoder().encode("plain"), false], ["messages", text, true]]));
    assert.equal(new TextDecoder().decode(files.get("readme")), "plain");
    assert.deepEqual(files.get("messages"), text);
    assert.throws(() => readZip(new Uint8Array(100)), /not a .zip archive/);
});

test("readRows splits lines and values, and accepts Windows line ends and empty lines", () => {
    assert.deepEqual(readRows("1,a\r\n2,b\n\n3,c\n"), [["1", "a"], ["2", "b"], ["3", "c"]]);
    assert.deepEqual(readRows("ham\tok, fine\n", "\t"), [["ham", "ok, fine"]]);
});

// --- The datasets -----------------------------------------------------------------------------

test("every dataset names its files, hashes, license and citation, and has a loader", () => {
    assert.deepEqual(Object.keys(LOADERS).sort(), Object.keys(DATASETS).sort());
    for (const [name, dataset] of Object.entries(DATASETS)) {
        for (const key of ["title", "description", "page", "license", "cite"]) {
            assert.ok(typeof dataset[key] === "string" && dataset[key] !== "", `${name}: ${key}`);
        }
        assert.ok(dataset.files.length > 0, name);
        for (const file of dataset.files) {
            assert.match(file.sha256, /^[0-9a-f]{64}$/, `${name}/${file.name}`);
            assert.ok(Number.isInteger(file.bytes) && file.bytes > 0, `${name}/${file.name}`);
            assert.ok(file.urls.length > 0 && file.urls.every((url) => /^https?:\/\//.test(url)), `${name}/${file.name}`);
        }
    }
});
