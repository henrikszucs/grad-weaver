import assert from "node:assert/strict";
import { execFile as execFileCallback } from "node:child_process";
import { readdir, readFile } from "node:fs/promises";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { promisify } from "node:util";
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

test("every module of src/ loads on its own: none needs another to be loaded first", async () => {
    const execFile = promisify(execFileCallback);
    const root = fileURLToPath(new URL("../src/", import.meta.url));
    // The build script, npm run dependency and npm run uninstall are tools that act when they run.
    const tools = new Set(["build.js", "dependency.js", "uninstall.js"].map((name) => join(root, name)));
    const modules = [];
    const walk = async (folder) => {
        for (const entry of await readdir(folder, { "withFileTypes": true })) {
            const path = join(folder, entry.name);
            if (entry.isDirectory()) {
                await walk(path);
            } else if (entry.name.endsWith(".js") && !tools.has(path)) {
                modules.push(path);
            }
        }
    };
    await walk(root);
    assert.ok(modules.length > 100, `${modules.length} modules`);
    // Each in a process of its own, a few at a time.
    const failures = [];
    const loadAlone = async (path) => {
        try {
            await execFile(process.execPath, ["--input-type=module", "--eval", `await import(${JSON.stringify(pathToFileURL(path).href)});`]);
        } catch (error) {
            // The line in which Node names the error, such as `Error: Unknown op "dense".`.
            const reason = String(error.stderr ?? "").split("\n").find((line) => /^[A-Za-z]*Error: /.test(line))?.trim() ?? error.message;
            failures.push(`${relative(root, path)}: ${reason}`);
        }
    };
    for (let i = 0; i < modules.length; i += 8) {
        await Promise.all(modules.slice(i, i + 8).map(loadAlone));
    }
    assert.deepEqual(failures, []);
});
