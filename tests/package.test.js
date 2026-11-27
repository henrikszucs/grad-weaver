import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import gw from "../src/index.js";

test("gw.version matches package.json", async () => {
    const manifest = JSON.parse(await readFile(new URL("../package.json", import.meta.url), "utf8"));
    assert.equal(gw.version, manifest.version);
});

test("the entry point exposes what is implemented", () => {
    assert.equal(typeof gw.memory, "function");
    assert.equal(typeof gw.data.Tensor, "function");
    assert.equal(typeof gw.ops.BATCH, "symbol");
    assert.equal(typeof gw.dtypes.Integer, "function");
    assert.equal(typeof gw.dtypes.Float, "function");
    assert.equal(typeof gw.dtypes.Codebook, "function");
    assert.ok(gw.dtypes.list().includes("float32"));
    assert.ok(new gw.errors.OutOfMemoryError("gpu0", 1024) instanceof gw.errors.GradWeaverError);
});

test("errors carry the resource they are about", () => {
    const memory = new gw.errors.OutOfMemoryError("gpu0", 1024);
    assert.equal(memory.name, "OutOfMemoryError");
    assert.equal(memory.resource, "gpu0");
    assert.equal(memory.bytes, 1024);

    const lost = new gw.errors.ResourceLostError("desktop", "channel closed");
    assert.equal(lost.resource, "desktop");
    assert.match(lost.message, /channel closed/);
});
