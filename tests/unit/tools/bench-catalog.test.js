// The benchmarks' catalog (tests/bench/catalog.js) against their folders: every entry point listed
// exists, every other file of a kind's folder is a helper or a page that another benchmark file
// names, and the runner lists them. Nothing here runs a benchmark.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { BENCHMARKS, KINDS } from "../../bench/catalog.js";

const BENCH = path.resolve(import.meta.dirname, "../../bench");
const NEEDS = new Set(["build", "datasets", "python", "browsers", "gpu"]);

// The files of tests/bench/ by path below it, and their text.
function files() {
    const found = new Map();
    const walk = (folder) => {
        for (const name of readdirSync(path.join(BENCH, folder))) {
            const relative = folder === "" ? name : `${folder}/${name}`;
            if (name === "baselines" || name === "__pycache__") {
                continue;
            }
            if (statSync(path.join(BENCH, relative)).isDirectory()) {
                walk(relative);
            } else {
                found.set(relative, readFileSync(path.join(BENCH, relative), "utf8"));
            }
        }
    };
    walk("");
    return found;
}

test("the catalog's kinds are tests/bench/'s folders, and each of its benchmarks is a file of its kind", () => {
    const folders = readdirSync(BENCH).filter((name) => statSync(path.join(BENCH, name)).isDirectory() && !["baselines", "shared", "__pycache__"].includes(name));
    assert.deepEqual(new Set(Object.keys(KINDS)), new Set(folders));
    assert.equal(new Set(BENCHMARKS.map((benchmark) => benchmark.name)).size, BENCHMARKS.length, "names are unique");
    for (const benchmark of BENCHMARKS) {
        assert.ok(existsSync(path.join(BENCH, benchmark.file)), `${benchmark.file} exists`);
        assert.ok(Object.hasOwn(KINDS, benchmark.kind), `${benchmark.name}: a kind of the catalog`);
        assert.ok(benchmark.needs.every((need) => NEEDS.has(need)), `${benchmark.name}: needs ${benchmark.needs}`);
        assert.ok(benchmark.minutes > 0 && [...benchmark.quick, ...benchmark.args].every((arg) => typeof arg === "string"), benchmark.name);
    }
});

test("every file of a kind's folder is in the catalog, or a helper or page that another benchmark file names", () => {
    const all = files();
    const listed = new Set(BENCHMARKS.map((benchmark) => benchmark.file));
    for (const [file] of all) {
        const [kind, name] = file.split("/");
        if (name === undefined || !Object.hasOwn(KINDS, kind) || listed.has(file)) {
            continue;
        }
        const named = [...all].some(([other, text]) => other !== file && text.includes(name.replace(/\.mjs$/, "")));
        assert.ok(named, `${file}: an entry point, then in catalog.js; or a helper or page that a benchmark file names`);
    }
});

test("npm run bench -- --list lists every benchmark", () => {
    const { status, stdout } = spawnSync(process.execPath, [path.join(BENCH, "run.mjs"), "--list"], { "encoding": "utf8" });
    assert.equal(status, 0);
    for (const benchmark of BENCHMARKS) {
        assert.match(stdout, new RegExp(`\\b${benchmark.name.split("/")[1].replace(/[.]/g, "\\.")}\\b`), benchmark.name);
    }
});
