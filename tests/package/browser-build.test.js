// The browser build, dist/gradweaver.browser.mjs, as the package hands it out: the library without
// the desktop backends, "cuda" and "vulkan", whose stand-ins (src/backend/desktop-stand-ins.js) it
// holds in their place; and the package's exports, which give it where "browser" is a condition (a
// bundler that builds for browsers) and as gradweaver/browser, and the full build elsewhere. What
// every bundle is checked for (training, threads, the named exports) is in dist.test.js.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { relative, resolve, sep } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { requireOnStrict } from "../helpers/strict.js";

const ROOT = resolve(import.meta.dirname, "..", "..");
const esmUrl = new URL("../../dist/gradweaver.mjs", import.meta.url);
const browserUrl = new URL("../../dist/gradweaver.browser.mjs", import.meta.url);
const problem = existsSync(esmUrl) && existsSync(browserUrl) ? null : "dist/ is missing; run \"npm run build\"";
const skip = problem ?? false;
requireOnStrict("dist/ is built", problem);

// The browser bundle holds the desktop backends' stand-ins (src/backend/desktop-stand-ins.js) in
// place of src/backend/desktop.js: its map names none of their files, or their FFI's.
test("the browser bundle holds nothing of the desktop backends, which the full one holds", { skip }, () => {
    const desktop = /src\/backend\/(cuda|vulkan)\/|src\/backend\/(gpu\/ffi|desktop)\.js$/;
    const sourcesOf = (url) => JSON.parse(readFileSync(new URL(`${url.pathname.split("/").pop()}.map`, url), "utf8")).sources;
    assert.deepEqual(sourcesOf(browserUrl).filter((source) => desktop.test(source)), []);
    assert.ok(sourcesOf(browserUrl).some((source) => source.endsWith("src/backend/desktop-stand-ins.js")), "the stand-ins are in it");
    assert.ok(sourcesOf(esmUrl).filter((source) => desktop.test(source)).length > 100, "the full bundle holds the desktop backends");
    const [full, browser] = [readFileSync(esmUrl, "utf8"), readFileSync(browserUrl, "utf8")];
    for (const name of ["node:ffi", "bun:ffi", "dlopen"]) {
        assert.ok(full.includes(name), `the full bundle names ${name}`);
        assert.ok(!browser.includes(name), `the browser bundle names ${name}`);
    }
    assert.ok(browser.length < full.length * 0.9, `the browser bundle has ${browser.length} characters, the full one ${full.length}`);
});

// "cuda" and "vulkan" stay names in the browser bundle: never available, refused with the build
// that has them, and a plugin's kernel for them registers as in the full bundle.
test("in the browser bundle, \"cuda\" and \"vulkan\" are refused with the build that has them, and take a plugin's kernel", { skip }, async () => {
    const { "default": gw } = await import(browserUrl);
    for (const backend of ["cuda", "vulkan"]) {
        assert.equal(await gw.backend.isAvailable(backend), false, backend);
        assert.deepEqual(await gw.backend.listDevices(backend), [], backend);
        await assert.rejects(gw.backend.addResource({ backend }), (error) => {
            assert.match(error.message, new RegExp(`^Backend "${backend}" is not in the browser build of GradWeaver \\(dist/gradweaver\\.browser\\.mjs\\): the full build, dist/gradweaver\\.mjs, has it`));
            return true;
        });
    }
    gw.backend.registerKernel({
        "op": "add",
        "backend": "cuda",
        "name": "plugin.add.browser",
        "interfaceVersion": gw.backend.interfaceVersion,
        "dtypes": ["float32"],
        "cost": () => 1,
        "create": () => ({ "run": (inputs, output) => output.data })
    });
    await assert.rejects(gw.backend.addResource({ "backend": "metal" }), /is not in this version of GradWeaver/);
});

// The file Node.js resolves `specifier` to from the repository's root, where the package refers to
// itself by its name, in a process of its own: by import (import.meta.resolve) or by require
// (require.resolve), with `conditions` set (--conditions). Its path from the root.
function resolved(specifier, { conditions = [], by = "import" } = {}) {
    const code = `console.log(${by === "import" ? "import.meta.resolve" : "require.resolve"}(${JSON.stringify(specifier)}))`;
    const flags = [...conditions.map((condition) => `--conditions=${condition}`), `--input-type=${by === "import" ? "module" : "commonjs"}`];
    const printed = execFileSync(process.execPath, [...flags, "-e", code], { "cwd": ROOT, "encoding": "utf8" }).trim();
    return relative(ROOT, by === "import" ? fileURLToPath(printed) : printed).split(sep).join("/");
}

// Node.js, Deno and Bun set no "browser" condition, and keep the full build; a bundler that builds
// for browsers sets it (as --conditions=browser does here), and gets the browser build, as does
// whoever names gradweaver/browser. "browser" comes before "import" in exports["."], since a
// resolver takes the first entry whose condition it sets.
test("the package gives Node.js the full build, and the browser build where \"browser\" is a condition and as gradweaver/browser", { skip }, () => {
    assert.equal(resolved("gradweaver"), "dist/gradweaver.mjs");
    assert.equal(resolved("gradweaver", { "by": "require" }), "dist/gradweaver.cjs");
    assert.equal(resolved("gradweaver", { "conditions": ["browser"] }), "dist/gradweaver.browser.mjs");
    assert.equal(resolved("gradweaver", { "conditions": ["browser"], "by": "require" }), "dist/gradweaver.browser.mjs");
    assert.equal(resolved("gradweaver/browser"), "dist/gradweaver.browser.mjs");
    assert.equal(resolved("gradweaver/browser", { "by": "require" }), "dist/gradweaver.browser.mjs");
});

// Each entry of the package's exports takes the one set of declarations (TypeScript reads the first
// condition it knows, "types"), and every file the exports and the fields name is built and in the
// package's "files", which is what npm packs. unpkg serves the file of its own field at the
// package's bare URL: the browser build, which a page can import (jsDelivr takes the "browser"
// condition of the exports, by its README).
test("every file of the package's exports and fields is built and shipped, both entries have the declarations, and unpkg's field names the browser build", { skip }, () => {
    const manifest = JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8"));
    for (const [entry, conditions] of Object.entries(manifest.exports)) {
        assert.deepEqual(Object.entries(conditions)[0], ["types", "./src/index.d.ts"], entry);
    }
    assert.equal(manifest.unpkg, manifest.exports["./browser"].default);
    const shipped = manifest.files.map((pattern) => new RegExp(`^${pattern.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replaceAll("*", "[^/]*")}${pattern.endsWith("/") ? "" : "$"}`));
    const fields = [manifest.main, manifest.module, manifest.unpkg, manifest.types];
    const targets = new Set([...fields, ...Object.values(manifest.exports).flatMap((conditions) => Object.values(conditions))]);
    for (const target of [...targets].map((each) => each.replace(/^\.\//, ""))) {
        assert.ok(existsSync(resolve(ROOT, target)), `${target} is built`);
        assert.ok(shipped.some((pattern) => pattern.test(target)), `${target} is in "files"`);
    }
});
