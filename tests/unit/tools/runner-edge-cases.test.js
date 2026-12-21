// The test runner's edge cases (tests/run.js, tests/runner/): what once held a run or broke it,
// each run here as the runner runs a file, on a file of its own in the temporary folder.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { parseArguments, testArguments } from "../../runner/plan.js";

// A file whose first test passes its limit while a server it opened listens: the test is left
// waiting, so that its `finally` never closes the server.
const STALLS = `import http from "node:http";
import { test } from "node:test";
test("stalls past its limit", async () => {
    const server = http.createServer(() => {});
    await new Promise((done) => server.listen(0, "127.0.0.1", done));
    try {
        await new Promise(() => {});
    } finally {
        server.close();
    }
});
test("runs after it", () => {});
`;

test("a test past its limit, whose server still listens, fails its run instead of holding it for ever (a browser test whose WebKit never finished closing held a whole run for hours)", () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-runner-"));
    try {
        const file = join(folder, "stalls.test.mjs");
        writeFileSync(file, STALLS);
        const args = testArguments(parseArguments(["--test-timeout=200"]), { "files": [], "concurrency": null });
        // Without NODE_TEST_CONTEXT, which node --test sets for its files' processes: with it, a
        // node --test in one reports to this run instead of running as the runner runs it.
        const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name !== "NODE_TEST_CONTEXT"));
        const run = spawnSync(process.execPath, [...args, file], { "encoding": "utf8", "timeout": 60000, env });
        assert.equal(run.error, undefined, "node --test ends by itself");
        assert.equal(run.status, 1, run.stdout);
        assert.match(run.stdout, /cancelled 1/);
        assert.match(run.stdout, /pass 1/);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
