// A model's start, in float32 and in bfloat16 (docs/plans/done/2026-12-29-faster-bfloat16-starts.md):
// each network of the zoo (networks.mjs) by the clock, in a process of its own for each backend and
// precision, as a pretrained model starts: its build (model.create), its weights imported from a
// model file of its own (exported beforehand from the network in float32, not timed), its first
// prediction of a batch, and the least of its later ones, each with its whole result read
// (data()), which the zoo's other benchmarks leave out (timing.mjs reads 4 bytes of it). The
// start is the three first together.
//
//   node tests/bench/zoo/zoo-start.mjs                      every network on every backend here
//   node tests/bench/zoo/zoo-start.mjs gpt2 bert-base --backends cuda,js --precisions bfloat16
//   --backends js,wasm,webgpu,vulkan,cuda (the default), --precisions float32,bfloat16, --runs 3
//   (later predictions timed, the least), --batch 1 (default the network's: its GPU batch, its
//   CPU one on "js" and "wasm"), --threads 8 ("wasm"'s), --json results.json
//
// It runs the sources (src/); "vulkan" and "cuda" need Node 26.9 or later. --within
// <network>:<backend>:<precision> with --out <file> is the process it starts.

import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import gw from "../../../src/index.js";
import { NETWORKS } from "./networks.mjs";

const SELF = fileURLToPath(import.meta.url);
const CPUS = new Set(["js", "wasm"]);
const LANGUAGE = new Set(["gpt2", "smollm-135m"]);

function parse(argv) {
    const options = { "names": [], "backends": ["js", "wasm", "webgpu", "vulkan", "cuda"], "precisions": ["float32", "bfloat16"], "runs": 3, "batch": null, "threads": 8, "json": null, "within": null, "out": null };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (["--backends", "--precisions"].includes(arg)) {
            options[arg.slice(2)] = (argv[++index] ?? "").split(",").filter((each) => each !== "");
        } else if (["--runs", "--batch", "--threads"].includes(arg)) {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (["--json", "--within", "--out"].includes(arg)) {
            options[arg.slice(2)] = argv[++index];
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

const errorOf = (error) => `${error.name}: ${String(error.message).split("\n")[0]}`;
const since = (start) => performance.now() - start;

// `network`'s inputs of a batch of `batch` made-up samples, on the host: a tensor of each input.
async function batchInputs(network, batch) {
    const samples = Array.from({ "length": batch }, (_, index) => network.sample(gw)(index));
    const inputs = [];
    for (let input = 0; input < [samples[0].x].flat().length; input++) {
        const parts = samples.map(({ x }) => [x].flat()[input]);
        const values = await Promise.all(parts.map((part) => part.data()));
        const joined = new values[0].constructor(values.reduce((size, each) => size + each.length, 0));
        values.reduce((at, each) => (joined.set(each, at), at + each.length), 0);
        inputs.push(new gw.data.Tensor(joined, [batch, ...parts[0].shape], { "dtype": parts[0].dtype }));
    }
    samples.forEach(({ x, y }) => [x, y].flat().forEach((tensor) => tensor.dispose()));
    return inputs;
}

// A model file of `network`'s own weights, in float32, as bytes.
async function fileOf(network, options) {
    const source = await network.create(gw, options);
    const chunks = [];
    try {
        await source.export((chunk) => {
            chunks.push(chunk.slice());
        });
    } finally {
        await source.dispose();
    }
    const file = new Uint8Array(chunks.reduce((size, chunk) => size + chunk.length, 0));
    chunks.reduce((at, chunk) => (file.set(chunk, at), at + chunk.length), 0);
    return file;
}

// One start, in this process: { batch, built, imported, first, later, values }, the times in ms.
async function startOf(options, name, backend, precision) {
    if (!(await gw.backend.isAvailable(backend))) {
        return { "error": "not available here" };
    }
    const network = NETWORKS[name];
    const resource = await gw.backend.addResource({ backend, "options": backend === "wasm" ? { "threads": options.threads } : {} });
    const batch = options.batch ?? (CPUS.has(backend) ? network.cpuBatch : network.batch);
    const inputs = await batchInputs(network, batch);
    const made = { "resources": [resource], ...(LANGUAGE.has(name) ? { "generation": true } : {}) };
    const file = await fileOf(network, made);
    let start = performance.now();
    const model = await network.create(gw, { ...made, "compile": precision === "float32" ? {} : { precision } });
    const built = since(start);
    start = performance.now();
    await model.importWeights(file);
    const imported = since(start);
    let values = 0;
    const predict = async () => {
        const begun = performance.now();
        const outputs = [await model.predict(inputs.length === 1 ? inputs[0] : inputs)].flat();
        values = (await Promise.all(outputs.map((tensor) => tensor.data()))).reduce((sum, each) => sum + each.length, 0);
        outputs.forEach((tensor) => tensor.dispose());
        return since(begun);
    };
    const first = await predict();
    let later = Infinity;
    for (let run = 0; run < options.runs; run++) {
        later = Math.min(later, await predict());
    }
    await model.dispose();
    inputs.forEach((tensor) => tensor.dispose());
    await gw.backend.removeResource(resource);
    return { batch, built, imported, first, later, values };
}

const ms = (time) => `${time.toFixed(time < 10 ? 2 : 0)} ms`;

function lineOf(row) {
    const label = `  ${row.network} ${row.precision} "${row.backend}"`;
    if (row.error !== undefined) {
        return `${label}: ${row.error}`;
    }
    const start = row.built + row.imported + row.first;
    const values = row.values < 1e6 ? `${row.values}` : `${(row.values / 1e6).toFixed(2)} M`;
    return `${label}, batch ${row.batch}: built ${ms(row.built)}, imported ${ms(row.imported)}, first prediction ${ms(row.first)}, later ${ms(row.later)} (${values} values read); start ${ms(start)}`;
}

const argv = process.argv.slice(2);
const options = parse(argv);
if (options.within !== null) {
    const [name, backend, precision] = options.within.split(":");
    const result = await startOf(options, name, backend, precision).catch((error) => ({ "error": errorOf(error) }));
    writeFileSync(options.out, JSON.stringify(result));
    process.exit(0);
}
const folder = mkdtempSync(join(tmpdir(), "zoo-start-"));
const passed = argv.filter((arg, index) => !["--json", "--backends", "--precisions"].includes(arg) && !["--json", "--backends", "--precisions"].includes(argv[index - 1]));
const rows = [];
try {
    for (const name of options.names) {
        for (const backend of options.backends) {
            for (const precision of options.precisions) {
                const out = join(folder, `${rows.length}.json`);
                const ended = spawnSync(process.execPath, [SELF, ...passed.filter((arg) => !Object.hasOwn(NETWORKS, arg)), "--within", `${name}:${backend}:${precision}`, "--out", out], { "stdio": ["ignore", "inherit", "inherit"] });
                const result = existsSync(out) ? JSON.parse(readFileSync(out, "utf8")) : { "error": `the process ended with ${ended.status ?? ended.signal}` };
                const row = { "network": name, backend, precision, ...result };
                rows.push(row);
                console.log(lineOf(row));
            }
        }
    }
} finally {
    rmSync(folder, { "recursive": true, "force": true });
}
if (options.json !== null) {
    writeFileSync(options.json, `${JSON.stringify({ "version": gw.version, "date": new Date().toISOString(), rows }, null, 4)}\n`);
}
process.exit(0);
