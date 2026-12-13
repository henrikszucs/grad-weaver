// Bugs fixed in the codecs of src/formats/, each with its test.

import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { test } from "node:test";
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
