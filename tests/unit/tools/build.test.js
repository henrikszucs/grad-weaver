// The library build's way of bundling code that the library imports dynamically: the codecs of
// src/formats/, reached through src/formats/load.js so that they can become a bundle of their own
// (decision 4 of the model formats plan). Until they do, each target bundles them into its one file,
// with the output options of src/build/library.js; and formats() loads them once. And the modules
// each bundle holds: the browser bundle the desktop backends' stand-ins, and nothing of the backends.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve, sep } from "node:path";
import { test } from "node:test";
import { rollup } from "rollup";
import { desktopStandIns, ENTRY, lineEnds, outputOf, TARGETS } from "../../../src/build/library.js";
import { formats } from "../../../src/formats/load.js";

const ROOT = resolve(import.meta.dirname, "..", "..", "..");
const LOAD = resolve(ROOT, "src", "formats", "load.js").replaceAll("\\", "/");

// The modules of the library bundled with `plugins`, as paths relative to the repository's root:
// those Rollup loaded (its cache's; its watchFiles stay empty, since lineEnds reads the files).
async function modulesOf(plugins) {
    const bundle = await rollup({ "input": ENTRY, "plugins": [...plugins, lineEnds], "onLog": () => {} });
    try {
        return bundle.cache.modules.map((module) => relative(ROOT, module.id).split(sep).join("/"));
    } finally {
        await bundle.close();
    }
}

// A module of the desktop backends ("cuda", "vulkan"), their FFI or the module that gives them.
const isDesktop = (file) => /^src\/backend\/(cuda|vulkan)\/|^src\/backend\/(gpu\/ffi|desktop)\.js$/.test(file);

test("the browser bundle holds the desktop backends' stand-ins and nothing of the backends, which the full bundle holds", async () => {
    const [full, browser] = [await modulesOf([]), await modulesOf([desktopStandIns])];
    for (const file of ["src/backend/desktop.js", "src/backend/cuda/index.js", "src/backend/vulkan/index.js", "src/backend/gpu/ffi.js"]) {
        assert.ok(full.includes(file), `the full bundle holds ${file}`);
    }
    assert.ok(!full.includes("src/backend/desktop-stand-ins.js"), "the full bundle holds no stand-ins");
    assert.deepEqual(browser.filter(isDesktop), [], "the browser bundle holds nothing of the desktop backends");
    assert.ok(browser.includes("src/backend/desktop-stand-ins.js"), "the browser bundle holds the stand-ins");
    assert.deepEqual(browser.filter((file) => file !== "src/backend/desktop-stand-ins.js" && !full.includes(file)), [], "the browser bundle holds nothing else that the full one does not");
    assert.deepEqual(TARGETS.filter((target) => target.browser).map((target) => target.file), ["gradweaver.browser.mjs"]);
});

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
