// npm run dependency (src/dependency/), what it says and how it ends, from made-up states: each
// dependency's lines with the commands that get it, the test categories this machine runs or
// what each skips and for what (from their needs in tests/categories.js), the exit code with and
// without --strict, and what runs for a planned command. Nothing is installed.

import assert from "node:assert/strict";
import { test } from "node:test";
import { resolveArgv } from "../../../src/dependency/get.js";
import { main } from "../../../src/dependency/index.js";
import { categoryLines, categoryStates, dependencyLines, exitCode, needsFrom, stateLines, summaryLines } from "../../../src/dependency/report.js";
import { CATEGORIES } from "../../categories.js";

const there = (key, part, fields = {}) => ({ key, part, "title": key, "required": false, "there": true, "detail": "1.0", "commands": [], ...fields });
const missing = (key, part, fields = {}) => there(key, part, { "there": false, "detail": null, "commands": [{ "text": `get ${key}`, "argv": ["get", key], "how": "system", "note": null }], ...fields });

// A machine that has everything.
const EVERYTHING = [
    there("node", "tools", { "required": true }),
    there("npm", "tools"),
    there("git", "tools"),
    there("packages", "packages", { "required": true }),
    there("chromium", "browsers"),
    there("firefox", "browsers"),
    there("webkit", "browsers"),
    there("gpu", "gpu", { "software": true, "adapter": "llvmpipe" }),
    there("vulkan", "gpu", { "software": true, "adapter": "llvmpipe" }),
    there("cuda", "gpu"),
    there("python", "python"),
    { "key": "nvidia", "part": "python", "title": "NVIDIA GPU", "info": true, "detail": "none: CPU builds" },
    there("pytorch", "python"),
    there("tensorflow", "python"),
    there("datasets", "datasets"),
    there("bun", "runtimes"),
    there("deno", "runtimes")
];
const replace = (states, ...changed) => states.map((state) => changed.find((each) => each.key === state.key) ?? state);
const report = (states) => Object.fromEntries(categoryStates(CATEGORIES, needsFrom(states), states.find((state) => state.key === "packages")?.there).map((state) => [state.name, state]));

test("a machine with everything runs every category, saying where the adapter is a software one", () => {
    const categories = report(EVERYTHING);
    assert.deepEqual(Object.keys(categories), CATEGORIES.map((category) => category.name));
    assert.ok(Object.values(categories).every((category) => category.runs === true));
    assert.equal(categories.gpu.text, "runs, on a software adapter (llvmpipe)");
    assert.equal(categories.unit.text, "runs");
    assert.equal(exitCode(EVERYTHING), 0);
    assert.equal(exitCode(EVERYTHING, { "strict": true }), 0);
    assert.deepEqual(summaryLines(EVERYTHING), ["Ready for the development set (npm test).", "Everything is there."]);
});

test("what each category skips, and for what", () => {
    const states = replace(EVERYTHING,
        missing("gpu", "gpu", { "detail": "no adapter" }),
        missing("firefox", "browsers"),
        missing("tensorflow", "python"),
        there("datasets", "datasets", { "there": "partly", "detail": "3 of 12 downloaded" }));
    const categories = report(states);
    assert.equal(categories.unit.runs, true);
    assert.equal(categories.gpu.runs, false);
    assert.equal(categories.gpu.text, "skips what needs gpu missing (no adapter)");
    assert.equal(categories.browser.runs, "partly");
    assert.equal(categories.browser.text, "runs, but skips what needs firefox not there");
    assert.equal(categories.reference.runs, false);
    assert.match(categories.reference.text, /^skips what needs tensorflow missing/);
    assert.equal(categories.datasets.runs, "partly");
    assert.equal(categories.datasets.text, "runs, but skips what needs datasets partly there (3 of 12 downloaded)");
    // Optional: the development set runs, so 0, but not under --strict.
    assert.equal(exitCode(states), 0);
    assert.equal(exitCode(states, { "strict": true }), 1);
    assert.match(summaryLines(states).at(-1), /optional .*: firefox, gpu, tensorflow, datasets\. With --system/);
});

test("without the npm packages, or Node 24, nothing runs and the exit code is 1", () => {
    const noPackages = replace(EVERYTHING, missing("packages", "packages", { "required": true }));
    assert.ok(Object.values(report(noPackages)).every((category) => category.text === "not before npm install"));
    assert.equal(exitCode(noPackages), 1);
    assert.match(summaryLines(noPackages)[0], /^Not ready for the development set \(npm test\): packages missing/);
    assert.equal(exitCode(replace(EVERYTHING, missing("node", "tools", { "required": true }))), 1);
    assert.equal(exitCode(EVERYTHING, { "failed": ["npm install (exit code 1)"] }), 1);
    assert.match(summaryLines(EVERYTHING, { "failed": ["npm install (exit code 1)"] })[0], /^Failed: npm install/);
    // An informational line (the NVIDIA GPU) is never missing.
    assert.equal(exitCode([{ "key": "nvidia", "info": true, "detail": "none" }], { "strict": true }), 0);
});

test("only the categories whose needs were checked are reported", () => {
    const tools = EVERYTHING.filter((state) => ["tools", "packages"].includes(state.part));
    // dist/ is built by npm test with the npm packages, so package/ and website/ are known too.
    assert.deepEqual(Object.keys(report(tools)), ["unit", "conformance", "package", "website"]);
    assert.deepEqual(Object.keys(report(EVERYTHING.filter((state) => state.part === "datasets"))), ["datasets"]);
    assert.deepEqual(categoryLines([]), []);
    assert.deepEqual(categoryLines(categoryStates(CATEGORIES.slice(0, 1), {}, true)), ["Test categories (npm test <name>)", "  unit  runs"]);
});

test("a dependency's lines: its version, or missing with each command and who runs it", () => {
    assert.deepEqual(dependencyLines(there("git", "tools", { "title": "git", "detail": "2.47.3" })), [`  ${"git".padEnd(24)}2.47.3`]);
    const bun = missing("bun", "runtimes", {
        "title": "Bun",
        "detail": "for the platform examples",
        "commands": [{ "text": "curl -fsSL https://bun.com/install | bash", "argv": null, "how": "manual", "note": "needs unzip" }]
    });
    assert.deepEqual(dependencyLines(bun), [
        `  ${"Bun".padEnd(24)}missing: for the platform examples`,
        `  ${"".padEnd(24)}get it: curl -fsSL https://bun.com/install | bash  (by hand; needs unzip)`
    ]);
    const auto = dependencyLines(missing("packages", "packages", { "commands": [{ "text": "npm install", "argv": ["npm", "install"], "how": "auto", "note": null }] }));
    assert.match(auto[1], /get it: npm install {2}\(npm run dependency does this\)/);
    assert.match(dependencyLines(missing("gpu", "gpu"))[1], /\(npm run dependency -- --system runs this\)/);
    const lines = stateLines(EVERYTHING);
    assert.equal(lines[0], "Node, npm and git");
    assert.ok(lines.includes("WebGPU, Vulkan and CUDA in Node") && lines.includes("Bun and Deno"));
});

test("what runs for a planned command: npm and npx playwright through this Node, sudo with this PATH", () => {
    const tools = { "node": "/node", "playwright": "/repo/node_modules/playwright/cli.js", "path": "/bin:/usr/bin", "npm": { "argv": ["/node", "/npm-cli.js"], "shell": false } };
    assert.deepEqual(resolveArgv(["npm", "install"], tools), { "argv": ["/node", "/npm-cli.js", "install"], "shell": false });
    assert.deepEqual(resolveArgv(["npx", "playwright", "install", "webkit"], tools).argv, ["/node", "/repo/node_modules/playwright/cli.js", "install", "webkit"]);
    assert.deepEqual(resolveArgv(["sudo", "env", "PATH=$PATH", "npx", "playwright", "install-deps", "webkit"], tools).argv, ["sudo", "env", "PATH=/bin:/usr/bin", "/node", "/repo/node_modules/playwright/cli.js", "install-deps", "webkit"]);
    assert.deepEqual(resolveArgv(["sudo", "apt-get", "install", "-y", "git"], tools).argv, ["sudo", "apt-get", "install", "-y", "git"]);
});

test("the tool loads without acting, and refuses a command line it cannot read before it checks anything", async (context) => {
    const errors = context.mock.method(console, "error", () => {});
    assert.equal(await main(["--no-such-option"]), 1);
    assert.match(errors.mock.calls[0].arguments[0], /Unknown argument --no-such-option/);
    const logs = context.mock.method(console, "log", () => {});
    assert.equal(await main(["--help"]), 0);
    assert.match(logs.mock.calls[0].arguments[0], /--for <category>/);
});
