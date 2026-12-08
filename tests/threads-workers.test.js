// The worker threads of a CPU device's pool (src/backend/js/threads/), where they start and how
// they end: the `workerUrl` option; an application bundled with the library into one file, whose
// workers run the application again (they start no pools of their own, and with `workerUrl` they
// do not run it at all); and a worker that ends by itself, which fails its pool rather than leave
// it waiting. The modules the workers start on here are in tests/threads-workers/.

import assert from "node:assert/strict";
import { execFile as execFileCallback } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { rollup } from "rollup";
import { listKernels } from "../src/backend/kernels.js";
import { ThreadPool } from "../src/backend/js/threads/pool.js";
import { CPU } from "./helpers.js";

const execFile = promisify(execFileCallback);
const moduleAt = (name) => new URL(`./threads-workers/${name}`, import.meta.url);
const LIBRARY = new URL("../src/index.js", import.meta.url);

// A job of 64 sums of 64 ones, on shared memory, and its result.
function sumsJob() {
    const x = new Float32Array(new SharedArrayBuffer(4 * 4096)).fill(1);
    const output = new Float32Array(new SharedArrayBuffer(4 * 64));
    return { "job": { "reduction": { "op": "sum", "smallest": -Infinity, "wrapped": false }, "x": { "data": x, "shape": [64, 64] }, "axes": [1], "split": "slices", "count": 64, output }, output };
}

// Resolves once `check()` no longer throws, trying for up to 10 seconds.
async function eventually(check) {
    for (let waited = 0; ; waited += 20) {
        try {
            return check();
        } catch (error) {
            if (waited >= 10000) {
                throw error;
            }
            await new Promise((resolve) => setTimeout(resolve, 20));
        }
    }
}

test("the workerUrl option is the URL of the library's module, which the workers start on", async () => {
    for (const workerUrl of [LIBRARY, LIBRARY.href]) {
        const device = await CPU.module.createDevice({ "resource": "worker-url", "options": { "threads": 3, workerUrl } });
        assert.equal(device.threads, 3);
        const { job, output } = sumsJob();
        device.pool.run("reduce", job, output);
        assert.ok(output.every((sum) => sum === 64));
        device.destroy();
    }
    const refused = (workerUrl, pattern, threads = 2) => assert.rejects(CPU.module.createDevice({ "resource": "worker-url", "options": { threads, workerUrl } }), pattern);
    await refused(5, /TypeError.*"workerUrl" option of the "\w+" backend must be the URL of the library's own file.*not 5/s);
    await refused("", /TypeError.*"workerUrl"/s);
    await refused(null, /TypeError.*"workerUrl"/s);
    await refused("dist/gradweaver.mjs", /TypeError.*is not a URL.*pathToFileURL/s);
    await refused("https://example.com/gradweaver.mjs", /TypeError.*in Node\.js a file: URL/s);
    // Checked for one thread too, which starts no workers.
    await refused(5, /TypeError.*"workerUrl"/s, 1);
});

test("a module that is not this library does not start a pool, with the reason", async () => {
    const start = (name) => ThreadPool.create(3, "js", false, moduleAt(name));
    await assert.rejects(start("exits.mjs"), /A thread of the CPU backend did not start on .*exits\.mjs: it exited \(code 3\)/);
    await assert.rejects(start("throws.mjs"), /did not start on .*throws\.mjs: this module does not load/);
    await assert.rejects(start("missing.mjs"), /did not start on .*missing\.mjs: /);
    await assert.rejects(start("other-version.mjs"), /started on .*other-version\.mjs, which is GradWeaver 0\.0\.0-other, not GradWeaver /);
});

test("a worker that ends by itself fails the pool where it blocks: no job waits for it, and later ones say why", async () => {
    const pool = await ThreadPool.create(3, "js", false, moduleAt("dying.mjs"));
    pool.share("die now", true);
    // The workers end before they hear of this job, or as it runs: it is computed all the same.
    const { job, output } = sumsJob();
    pool.run("reduce", job, output);
    assert.ok(output.every((sum) => sum === 64));
    // Back in the event loop, the pool hears that they ended.
    await eventually(() => assert.throws(() => pool.run("reduce", job, output), /A thread of the "js" backend ended, and its resource's threads with it: it exited \(code 7\)\. Remove the resource and add it again\./));
    pool.destroy();
});

test("a worker that ends by itself fails the job that is waited for asynchronously, and later ones", async () => {
    const pool = await ThreadPool.create(3, "js", true, moduleAt("dying.mjs"));
    const { job, output } = sumsJob();
    await pool.run("reduce", job, output);
    assert.ok(output.every((sum) => sum === 64));
    pool.share("die in the next job", true);
    await assert.rejects(pool.run("reduce", job, output), /A thread of the "js" backend ended.*it exited \(code 7\)/);
    await assert.rejects(pool.run("reduce", job, output), /A thread of the "js" backend ended/);
    pool.destroy();
});

test("js.matmulTransposed.rows makes each transpose of a batch of products once", () => {
    const kernel = listKernels("js", "matmulTransposed").find(({ name }) => name === "js.matmulTransposed.rows");
    // Attention's scores: the query's heads times the key's, both transposed.
    const query = { "shape": [2, 5, 3, 4], "dtype": "float32", "data": Float32Array.from({ "length": 120 }, (_, index) => index % 7) };
    const key = { "shape": [2, 6, 3, 4], "dtype": "float32", "data": Float32Array.from({ "length": 144 }, (_, index) => index % 5) };
    const node = { "op": "matmulTransposed", "attrs": { "axesA": [0, 2, 1, 3], "axesB": [0, 2, 3, 1] }, "inputs": [query, key], "output": { "shape": [2, 3, 5, 6], "dtype": "float32" } };
    // The reference kernels are kept in a Map by op: each transpose made looks its kernel up.
    const get = Map.prototype.get;
    let transposes = 0;
    Map.prototype.get = function (name) {
        const found = get.call(this, name);
        transposes += name === "transpose" && typeof found === "function" ? 1 : 0;
        return found;
    };
    let result;
    try {
        result = kernel.create(node, null).run([query, key], { ...node.output, "data": new Float32Array(180) });
    } finally {
        Map.prototype.get = get;
    }
    assert.equal(transposes, 2);
    // Sample 1, head 2, step 4, position 5: the sum over the 4 numbers of the head.
    const expected = [0, 1, 2, 3].reduce((sum, d) => sum + query.data[((1 * 5 + 4) * 3 + 2) * 4 + d] * key.data[((1 * 6 + 5) * 3 + 2) * 4 + d], 0);
    assert.equal(result[((1 * 3 + 2) * 5 + 4) * 6 + 5], expected);
});

// The application of tests/threads-workers/app.mjs and the library in one file, as a bundler
// makes it, in a new folder; resolves to { file, folder }.
async function bundledApplication() {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-app-"));
    const bundle = await rollup({ "input": fileURLToPath(moduleAt("app.mjs")), "external": (id) => !id.startsWith(".") && !/^(\/|\w:[\\/])/.test(id), "onwarn": () => {} });
    const file = join(folder, "app.mjs");
    await bundle.write({ file, "format": "es", "inlineDynamicImports": true });
    await bundle.close();
    return { file, folder };
}

// Runs the bundled application; resolves to the lines of its log.
async function runApplication({ file, folder }, name, backend, workerUrl, lines) {
    const log = join(folder, `${name}.log`);
    await execFile(process.execPath, [file], { "env": { ...process.env, "APP_LOG": log, "APP_BACKEND": backend, "APP_WORKER_URL": workerUrl, "APP_LINES": String(lines) }, "timeout": 60000 });
    return readFileSync(log, "utf8").split("\n").filter((line) => line !== "");
}

test("an application bundled with the library: its workers start no pools of their own, and with workerUrl do not run it", { "timeout": 180000 }, async () => {
    const application = await bundledApplication();
    try {
        for (const backend of ["js", "wasm"]) {
            // Its two workers start on the application's file and run its code once each: their
            // resources are refused, which ends it there.
            const again = await runApplication(application, `${backend}-again`, backend, "", 5);
            assert.deepEqual(again.filter((line) => line.startsWith("start")).sort(), ["start main", "start worker", "start worker"]);
            assert.deepEqual(again.filter((line) => line.startsWith("added")), ["added 3"]);
            const refused = again.filter((line) => line.startsWith("refused"));
            assert.equal(refused.length, 2);
            refused.forEach((line) => assert.match(line, new RegExp(`The "${backend}" backend starts no threads inside one of its own.*"workerUrl" option`)));
            // With the library's own module as workerUrl, the application runs once.
            const once = await runApplication(application, `${backend}-once`, backend, LIBRARY.href, 2);
            assert.deepEqual(once, ["start main", "added 3"]);
        }
    } finally {
        rmSync(application.folder, { "recursive": true, "force": true });
    }
});
