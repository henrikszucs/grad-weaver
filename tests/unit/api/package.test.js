// The package: its version, what the entry point exposes, errors, and that every module of src/
// loads on its own.

import assert from "node:assert/strict";
import { readdir, readFile } from "node:fs/promises";
import { availableParallelism } from "node:os";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import gw from "../../../src/index.js";

// What a worker that loads one module runs: it imports the module whose URL it is given, and
// answers null, or the error it failed with.
const LOADER = [
    "const { parentPort, workerData } = require(\"node:worker_threads\");",
    "import(workerData).then(() => parentPort.postMessage(null), (error) => parentPort.postMessage(`${error?.name}: ${error?.message}`));"
].join("\n");

// Loads a module in a worker thread of its own, whose module graph starts empty, and resolves to
// null, or to why it failed.
function loadAlone(path) {
    return new Promise((resolve) => {
        const worker = new Worker(LOADER, { "eval": true, "workerData": pathToFileURL(path).href });
        const finish = (reason) => {
            worker.terminate();
            resolve(reason);
        };
        worker.once("message", finish);
        worker.once("error", (error) => finish(`${error.name}: ${error.message}`));
        worker.once("exit", (code) => finish(`the worker exited with code ${code} before it answered`));
    });
}

test("gw.version matches package.json", async () => {
    const manifest = JSON.parse(await readFile(new URL("../../../package.json", import.meta.url), "utf8"));
    assert.equal(gw.version, manifest.version);
});

test("the entry point exposes what is implemented", () => {
    assert.equal(typeof gw.memory, "function");
    assert.equal(typeof gw.data.Tensor, "function");
    assert.equal(typeof gw.data.tokenizers.BytePair, "function");
    assert.equal(typeof gw.data.tokenizers.WordPiece, "function");
    assert.equal(typeof gw.ops.BATCH, "symbol");
    assert.equal(typeof gw.dtypes.Integer, "function");
    assert.equal(typeof gw.dtypes.Float, "function");
    assert.equal(typeof gw.dtypes.Codebook, "function");
    assert.ok(gw.dtypes.list().includes("float32"));
    assert.ok(new gw.errors.OutOfMemoryError("gpu0", 1024) instanceof gw.errors.GradWeaverError);
});

// One way in and one way out (docs/plans/done/2026-12-12-model-formats.md): import() and
// importWeights() replaced load() and loadWeights(), which are not kept as other names.
test("models come in through gw.model.import() and model.importWeights(), and the old names are gone", async () => {
    assert.equal(typeof gw.model.import, "function");
    assert.equal(gw.model.load, undefined);
    const input = new gw.layers.Input({ "shape": [2] });
    const output = new gw.layers.Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    try {
        assert.equal(typeof model.importWeights, "function");
        assert.equal(model.loadWeights, undefined);
    } finally {
        await model.dispose();
    }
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
    const root = fileURLToPath(new URL("../../../src/", import.meta.url));
    // The build script, npm run dependency, npm run uninstall, npm run website and the scripts
    // that make the website demos' data and weights are tools that act when they run.
    const tools = new Set(["build/index.js", "dependency/index.js", "features/index.js", "uninstall.js", "serve.js", "website/demos/data.js", "website/demos/train.js"].map((name) => join(root, name)));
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
    // Each in a worker thread of its own, as many at a time as the machine has cores.
    const failures = [];
    let next = 0;
    const loader = async () => {
        while (next < modules.length) {
            const path = modules[next++];
            const reason = await loadAlone(path);
            if (reason !== null) {
                failures.push(`${relative(root, path)}: ${reason}`);
            }
        }
    };
    await Promise.all(Array.from({ "length": availableParallelism() }, loader));
    assert.deepEqual(failures, []);
});
