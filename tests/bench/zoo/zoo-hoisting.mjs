// The work on weights kept between runs, on and off (docs/plans/done/2026-12-29-work-on-weights-kept.md,
// step 5): each network of the zoo (networks.mjs) built twice on one resource, with
// compile.hoisting true and false, and the two timed in turns by the clock, each the least of its
// runs: a prediction of a batch (timing.mjs's: its input on the device, waited for by a read of 4
// bytes), a batch of an evaluation and a training step (a fit() of many batches), their samples
// kept on the resource after their first pass (cacheMemory: the steps timed, not the samples made
// up on the host), and for the language models a token of generation (the best token each time
// after a prompt of 16, as the plan measured it). Then, in a process of its own each, a model's
// first prediction (the model built and its steps compiled, its kept part's first run among
// them), the memory its resource holds after it, and on "vulkan" and "cuda" the dispatches of a
// later prediction. Each backend is timed in a process of its own (a GPU backend timed after
// another in one process is slower). A training step keeps nothing where all its weights train
// (the zoo's networks): its two rows then differ by the GPU's clock alone, which can take several
// seconds of load to rise, so a long step needs a longer --warm-up.
//
//   node tests/bench/zoo/zoo-hoisting.mjs                         every network on "webgpu", "vulkan" and "cuda"
//   node tests/bench/zoo/zoo-hoisting.mjs gpt2 --kinds generation --backends cuda,vulkan
//   --kinds prediction,evaluation,step,generation,first (default all; generation is the language
//   models' alone), --precisions float32,bfloat16, --runs 3, --batch 1 (the predictions' and
//   evaluations'; default the network's), --batches 10 (an evaluation's and a timed fit's),
//   --tokens 48, --warm-up 4 (seconds of each kind before it is timed), --threads 8 (a CPU
//   backend's: float32 alone there), --json results.json
//
// It runs the sources (src/); "vulkan" and "cuda" need Node 26.9 or later. --within <backend> and
// --first <network>:<backend>:<precision>:<on|off> with --out <file> are the processes it starts.

import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import gw from "../../../src/index.js";
import { NETWORKS } from "./networks.mjs";
import { errorOf, firstRun, GPUS, SIDES, timedRows } from "./zoo-hoisting-runs.mjs";

const SELF = fileURLToPath(import.meta.url);
const KINDS = ["prediction", "evaluation", "step", "generation", "first"];

function parse(argv) {
    const options = {
        "names": [], "backends": ["webgpu", "vulkan", "cuda"], "precisions": ["float32", "bfloat16"], "kinds": KINDS, "runs": 3, "batch": null,
        "batches": 10, "tokens": 48, "warmUp": 4, "threads": 8, "json": null, "within": null, "first": null, "out": null
    };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (["--backends", "--precisions", "--kinds"].includes(arg)) {
            options[arg.slice(2)] = (argv[++index] ?? "").split(",").filter((each) => each !== "");
        } else if (["--runs", "--batch", "--batches", "--tokens", "--threads"].includes(arg)) {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg === "--warm-up") {
            options.warmUp = Number(argv[++index]);
        } else if (["--json", "--within", "--first", "--out"].includes(arg)) {
            options[arg.slice(2)] = argv[++index];
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    const unknown = options.kinds.find((kind) => !KINDS.includes(kind));
    if (unknown !== undefined) {
        throw new Error(`Unknown kind ${unknown} (the kinds: ${KINDS.join(", ")}).`);
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

const mib = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MiB`;
const change = (on, off) => `${on <= off ? "" : "+"}${((on - off) / off * 100).toFixed(1)}%`;
const label = (row) => `  ${row.network ?? ""} ${row.precision ?? ""} "${row.backend}"`;
const NAMES = { "prediction": "a prediction", "evaluation": "an evaluation's batch", "step": "a training step", "generation": "a token of one prompt", "first": "the first prediction" };

function lineOf(row) {
    if (row.error !== undefined) {
        return `${label(row)}${row.kind ? ` ${NAMES[row.kind]}` : ""}: ${row.error}`;
    }
    const what = row.kind === "generation" ? NAMES.generation : `${NAMES[row.kind]} of ${row.batch}`;
    const time = `${what}: ${row.on.toFixed(3)} ms kept, ${row.off.toFixed(3)} ms not (${change(row.on, row.off)})`;
    if (row.kind !== "first") {
        return `${label(row)} ${time}`;
    }
    const counts = row.dispatches ? `; ${row.dispatches.on} dispatches kept, ${row.dispatches.off} not` : "";
    return `${label(row)} ${time}; built in ${row.built.on.toFixed(0)} and ${row.built.off.toFixed(0)} ms; ${mib(row.memory.on)} held kept, ${mib(row.memory.off)} not${counts}`;
}

// The first rows, each side's run in a process of its own, the least of `runs`.
function firstRows(options, child) {
    const rows = [];
    for (const name of options.names) {
        for (const backend of options.backends) {
            for (const precision of options.precisions.filter((each) => GPUS.has(backend) || each === "float32")) {
                const network = NETWORKS[name];
                const row = { "network": name, backend, precision, "kind": "first", "batch": options.batch ?? (GPUS.has(backend) ? network.batch : network.cpuBatch) };
                const runs = { "on": [], "off": [] };
                for (let run = 0; run < options.runs; run++) {
                    for (const side of SIDES) {
                        runs[side].push(child(["--first", `${name}:${backend}:${precision}:${side}`]));
                    }
                }
                const failed = [...runs.on, ...runs.off].find((run) => run.error !== undefined);
                if (failed !== undefined) {
                    row.error = failed.error;
                } else {
                    const least = (side) => runs[side].reduce((best, run) => (run.first < best.first ? run : best));
                    const [on, off] = [least("on"), least("off")];
                    Object.assign(row, { "on": on.first, "off": off.first, "built": { "on": on.built, "off": off.built }, "memory": { "on": on.memory, "off": off.memory } });
                    row.dispatches = on.dispatches === null ? null : { "on": on.dispatches, "off": off.dispatches };
                }
                rows.push(row);
                console.log(lineOf(row));
            }
        }
    }
    return rows;
}

const argv = process.argv.slice(2);
const options = parse(argv);
if (options.within !== null || options.first !== null) {
    const [name, backend, precision, side] = (options.first ?? "").split(":");
    const result = options.within !== null ? await timedRows(options, options.within, (row) => console.log(lineOf(row)))
        : await firstRun(options, name, backend, precision, side).catch((error) => ({ "error": errorOf(error) }));
    writeFileSync(options.out, JSON.stringify(result));
    process.exit(0);
}
const folder = mkdtempSync(join(tmpdir(), "zoo-hoisting-"));
const passed = argv.filter((arg, index) => !["--json", "--backends"].includes(arg) && !["--json", "--backends"].includes(argv[index - 1]));
let children = 0;
const child = (args) => {
    const out = join(folder, `${children++}.json`);
    const result = spawnSync(process.execPath, [SELF, ...passed, ...args, "--out", out], { "stdio": ["ignore", "inherit", "inherit"] });
    return existsSync(out) ? JSON.parse(readFileSync(out, "utf8")) : { "error": `the process ended with ${result.status ?? result.signal}` };
};
const rows = [];
try {
    if (options.kinds.some((kind) => kind !== "first")) {
        for (const backend of options.backends) {
            console.log(`"${backend}", the kept work on and off in turns:`);
            const result = child(["--within", backend]);
            rows.push(...(Array.isArray(result) ? result : [{ backend, ...result }]));
        }
    }
    if (options.kinds.includes("first")) {
        console.log("The first prediction, each in a process of its own:");
        rows.push(...firstRows(options, child));
    }
} finally {
    rmSync(folder, { "recursive": true, "force": true });
}
if (options.json !== null) {
    writeFileSync(options.json, `${JSON.stringify({ "version": gw.version, "date": new Date().toISOString(), rows }, null, 4)}\n`);
}
process.exit(0);
