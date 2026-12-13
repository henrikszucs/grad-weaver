// The library build's way of bundling code that the library imports dynamically: the codecs of
// src/formats/, reached through src/formats/load.js so that they can become a bundle of their own
// (decision 4 of the model formats plan). Until they do, each target bundles them into its one file,
// with the output options of src/build/library.js; and formats() loads them once.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { rollup } from "rollup";
import { lineEnds, outputOf, TARGETS } from "../../../src/build/library.js";
import { formats } from "../../../src/formats/load.js";

const LOAD = resolve(import.meta.dirname, "..", "..", "..", "src", "formats", "load.js").replaceAll("\\", "/");

test("code that loads the codecs through formats() bundles into one file for every target", async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-build-"));
    try {
        const entry = join(folder, "entry.js");
        writeFileSync(entry, `import { formats } from "${LOAD}";\nexport const open = async (bytes) => (await formats()).openZip(bytes);\n`);
        const bundle = await rollup({ "input": entry, "plugins": [lineEnds], "onLog": () => {} });
        try {
            for (const target of TARGETS) {
                const { output } = await bundle.generate(outputOf(target));
                assert.equal(output.filter((part) => part.type === "chunk").length, 1, `${target.file}: one file`);
                assert.match(output[0].code, /central directory/, `${target.file}: the codecs are inside it`);
            }
        } finally {
            await bundle.close();
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});

test("formats() loads the codecs once", async () => {
    const [a, b] = await Promise.all([formats(), formats()]);
    assert.equal(a, b);
    assert.equal(typeof a.openZip, "function");
    assert.equal(typeof a.readPickle, "function");
});
