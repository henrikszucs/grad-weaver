// Runs benchmarks by kind or by name, from the catalog (catalog.js); npm run bench runs it.
//
//   npm run bench                                the training benchmark (training/train.mjs), as ever
//   npm run bench -- mnist --backend vulkan      ... with its own arguments
//   npm run bench -- --list                      the kinds and benchmarks, what each needs (and
//                                                what this machine lacks), about how long it runs
//   npm run bench -- large                       every benchmark of a kind
//   npm run bench -- large-profile kernels/long-rows    these (by name, with or without the kind)
//   npm run bench -- kernels --quick             with the catalog's quick arguments: fewer runs and
//                                                sizes, to see that nothing broke (never a baseline)
//   npm run bench -- large-profile -- gpt2 --backend cuda    after a second --, arguments for each
//
// It builds dist/ once first where a chosen benchmark needs it, passes over one whose datasets,
// Python or browsers are missing (saying so), runs the rest one after another, each in a process
// of its own, and ends with each one's time and outcome. A Python benchmark runs in .venvs/pytorch.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { venvPython } from "../../src/dependency/python/find.js";
import { BENCHMARKS, KINDS } from "./catalog.js";

const HERE = import.meta.dirname;
const ROOT = path.resolve(HERE, "../..");

// Whether this machine has what a benchmark needs ("gpu" is found out by the benchmark itself).
const HAS = {
    "build": () => true,
    "gpu": () => true,
    "datasets": () => existsSync(path.join(ROOT, "datasets", "downloads")),
    "python": () => existsSync(venvPython("pytorch")),
    "browsers": () => existsSync(path.join(ROOT, "node_modules", "playwright"))
};
const HOW = { "datasets": "npm run dependency -- --datasets", "python": "npm run dependency -- --python", "browsers": "npm run dependency -- --browsers" };
const missingOf = (benchmark) => benchmark.needs.filter((need) => !HAS[need]());

// The benchmarks a word names: a kind, a name, or a name without its kind.
function named(word) {
    if (Object.hasOwn(KINDS, word)) {
        return BENCHMARKS.filter((benchmark) => benchmark.kind === word);
    }
    return BENCHMARKS.filter((benchmark) => benchmark.name === word || benchmark.name.split("/")[1] === word);
}

function list() {
    for (const [kind, what] of Object.entries(KINDS)) {
        console.log(`\n${kind}/: ${what}`);
        for (const benchmark of BENCHMARKS.filter((each) => each.kind === kind)) {
            const missing = missingOf(benchmark);
            const needs = benchmark.needs.map((need) => (missing.includes(need) ? `${need} (missing)` : need)).join(", ");
            console.log(`  ${benchmark.name.split("/")[1].padEnd(26)} ~${String(benchmark.minutes).padStart(2)} min  ${benchmark.measures}`);
            console.log(`  ${"".padEnd(26)}          needs: ${needs || "nothing more"}; quick: ${benchmark.quick.join(" ") || "as it is"}`);
        }
    }
}

function run(benchmark, extra) {
    const file = path.join(HERE, benchmark.file);
    const command = benchmark.file.endsWith(".py") ? venvPython("pytorch") : process.execPath;
    const started = performance.now();
    console.log(`\n=== ${benchmark.name} ${[...benchmark.args, ...extra].join(" ")}`);
    const { status, error } = spawnSync(command, [file, ...benchmark.args, ...extra], { "cwd": ROOT, "stdio": "inherit" });
    return { "minutes": (performance.now() - started) / 60000, "ok": status === 0 && !error, "note": error?.message ?? (status === 0 ? "" : `exit ${status}`) };
}

const argv = process.argv.slice(2);
const split = argv.indexOf("--");
const [own, passed] = split === -1 ? [argv, []] : [argv.slice(0, split), argv.slice(split + 1)];
if (own.includes("--list")) {
    list();
    process.exit(0);
}
const quick = own.includes("--quick");
const words = own.filter((word) => word !== "--quick");
const unknown = words.filter((word) => named(word).length === 0);
// Where no word names a benchmark, every argument is the training benchmark's, as npm run bench's were.
const train = BENCHMARKS.find((benchmark) => benchmark.name === "training/train");
let plan = [{ "benchmark": train, "extra": [...(quick ? train.quick : []), ...words, ...passed] }];
if (unknown.length < words.length) {
    if (unknown.length > 0) {
        console.error(`No benchmark or kind is called ${unknown.join(", ")} (npm run bench -- --list lists them; a benchmark's own arguments go after a second --).`);
        process.exit(2);
    }
    plan = [...new Set(words.flatMap(named))].map((benchmark) => ({ benchmark, "extra": [...(quick ? benchmark.quick : []), ...passed] }));
}

const runnable = plan.filter(({ benchmark }) => missingOf(benchmark).length === 0);
for (const { benchmark } of plan.filter((each) => !runnable.includes(each))) {
    const missing = missingOf(benchmark);
    console.log(`Passing over ${benchmark.name}: it needs ${missing.join(", ")} (${missing.map((need) => HOW[need]).join("; ")}).`);
}
if (runnable.some(({ benchmark }) => benchmark.needs.includes("build"))) {
    console.log("Building dist/ first.");
    const { status } = spawnSync(process.execPath, [path.join(ROOT, "src", "build", "index.js")], { "cwd": ROOT, "stdio": "inherit" });
    if (status !== 0) {
        process.exit(status ?? 1);
    }
}
const outcomes = runnable.map(({ benchmark, extra }) => ({ benchmark, ...run(benchmark, extra) }));
if (outcomes.length > 1) {
    console.log(`\n${"benchmark".padEnd(36)} minutes  outcome`);
    for (const { benchmark, minutes, ok, note } of outcomes) {
        console.log(`${benchmark.name.padEnd(36)} ${minutes.toFixed(1).padStart(7)}  ${ok ? "done" : `failed (${note})`}`);
    }
}
process.exit(outcomes.every(({ ok }) => ok) ? 0 : 1);
