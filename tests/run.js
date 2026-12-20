// The test runner, `npm test`: picks categories of tests/categories.js (the development set unless
// told otherwise), builds dist/ where a picked category tests it, runs node --test on their files,
// and ends by saying what it ran and what it left out, and how to run that. `node tests/run.js
// --help` says how to pick. The files of a category that limits how many run at once (the zoo's)
// run after the others, in a run of their own. Imports nothing from node_modules/.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { CATEGORIES, COVERS } from "./categories.js";
import { changedPicks } from "./runner/changed.js";
import { categoryOf, parseArguments, planRun, runsOf, summaryLines, USAGE } from "./runner/plan.js";
import { changedPaths, importersOf, listTestFiles, ROOT } from "./runner/repository.js";

// Each test file may take this long (browsers, Python and the GPU take minutes); --test-timeout=... overrides it.
const TIMEOUT = "--test-timeout=600000";

function fail(message) {
    console.error(`tests/run.js: ${message}`);
    process.exit(2);
}

// The categories, what each holds and needs, and how many test files it has.
function list(files) {
    console.log("The test categories (tests/categories.js); npm test runs those marked default:\n");
    for (const category of CATEGORIES) {
        const count = files.filter((file) => categoryOf(file, CATEGORIES) === category).length;
        const marks = [category.default ? "default" : "", category.build ? "builds dist/" : ""].filter(Boolean).join(", ");
        console.log(`${category.name.padEnd(12)}${String(count).padStart(3)} file${count === 1 ? "" : "s"}${marks ? `  (${marks})` : ""}`);
        console.log(`${" ".repeat(12)}${category.summary}`);
        console.log(`${" ".repeat(12)}needs ${category.requires}\n`);
    }
}

let options;
try {
    options = parseArguments(process.argv.slice(2));
} catch (error) {
    fail(`${error.message}\n\n${USAGE}`);
}
if (options.help) {
    console.log(USAGE);
    process.exit(0);
}
const files = listTestFiles(CATEGORIES);
if (options.list) {
    list(files);
    process.exit(0);
}

let changed = null;
if (options.changed) {
    let paths;
    try {
        paths = changedPaths();
    } catch (error) {
        fail(`--changed needs git: ${error.message}`);
    }
    const picks = changedPicks(paths, { files, "categories": CATEGORIES, "covers": COVERS, "importers": importersOf(), "exists": (each) => existsSync(path.join(ROOT, each)) });
    console.log(`Changed since HEAD, untracked files included: ${paths.length} path${paths.length === 1 ? "" : "s"}, and what they can have touched:`);
    picks.lines.forEach((line) => console.log(line));
    console.log("This is a quick check: npm run test:all is what proves a change before a commit.\n");
    changed = picks.files;
}

let plan;
try {
    plan = planRun(options, files, CATEGORIES, changed);
} catch (error) {
    fail(error.message);
}
if (plan.files.length === 0) {
    console.log("Nothing to run.");
    process.exit(0);
}

if (plan.build) {
    const building = CATEGORIES.filter((category) => category.build && plan.files.some((file) => categoryOf(file, CATEGORIES) === category));
    console.log(`Building dist/ for ${building.map((category) => category.name).join(", ")} (--no-build tests dist/ as it is).`);
    const build = spawnSync(process.execPath, [path.join("src", "build", "index.js")], { "cwd": ROOT, "stdio": "inherit" });
    if (build.status !== 0) {
        fail("the build failed");
    }
}

const args = options.wasm ? ["--import", "./tests/helpers/on-wasm.js", "--test"] : ["--test"];
if (!options.passThrough.some((arg) => arg.startsWith("--test-timeout"))) {
    args.push(TIMEOUT);
}
// A run of node --test, or one per category that limits how many of its files run at once
// (runsOf()): the given options of node --test after the limit, so that they win.
const start = performance.now();
let status = 0;
for (const run of runsOf(plan.files, CATEGORIES)) {
    const limit = run.concurrency === null ? [] : [`--test-concurrency=${run.concurrency}`];
    const result = spawnSync(process.execPath, [...args, ...limit, ...options.passThrough, ...run.files.map((file) => `tests/${file}`)], { "cwd": ROOT, "stdio": "inherit" });
    status ||= result.status ?? 1;
}
console.log("");
summaryLines(plan, CATEGORIES, (performance.now() - start) / 1000).forEach((line) => console.log(line));
process.exit(status);
