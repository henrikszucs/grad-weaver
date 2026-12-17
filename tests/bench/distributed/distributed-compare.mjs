// GradWeaver's distribution beside PyTorch's, on two processes of this computer: each process
// computes on CPU threads of its own (one by default), the two joined over TCP on localhost, both
// frameworks alike (GradWeaver's "remote" resource, PyTorch's gloo). The benchmarks' networks on
// made-up samples, and eight Dense layers of 1,024 units, whose halves take equal work; Adam;
// milliseconds per batch, and the speed against one process:
//
//   one         one process trains the batch
//   divided     both, each half of every batch, the gradients exchanged at every step
//               (GradWeaver's resources without `distribution`; PyTorch's DistributedDataParallel)
//   rounds      each trains whole batches alone, the weights averaged every --period batches of
//               each (GradWeaver's syncEvery; PyTorch's PeriodicModelAverager, local SGD)
//   sections    the network cut after half of its layers with weights but the scores' (rounded
//               up), one half each, --microbatches parts of every batch (GradWeaver's sections;
//               PyTorch's pipelining, GPipe's schedule)
//
//   node tests/bench/distributed/distributed-compare.mjs             mnist, mnist-cnn, cifar10-cnn, dense-8x1024
//   node tests/bench/distributed/distributed-compare.mjs mnist-cnn --modes one,divided
//   --threads 1, --steps 20 (timed), --runs 3 (the median counts), --period 8, --microbatches 4,
//   --frameworks gradweaver,pytorch, --json results.json
//
// GradWeaver's other process is this script with --serve <port> (it offers a "wasm" resource),
// started and ended by it; samples stay there (cacheMemory.remote), as PyTorch's stay in each of
// its processes. PyTorch runs in .venvs/pytorch/ (npm run dependency -- pytorch), from
// distributed_reference.py. It runs the built library (dist/).

import { spawn } from "node:child_process";
import { writeFile } from "node:fs/promises";
import net from "node:net";
import path from "node:path";
import gw from "gradweaver";
import { findPython } from "../../helpers/python.js";
import { madeUpSamples, offer, socketTransport, GRADWEAVER, framed, threadsOf } from "./distributed-work.mjs";
import { linesOf } from "../shared/references.mjs";
import { BENCHMARKS } from "../shared/workloads.mjs";

const MODES = ["one", "divided", "rounds", "sections"];
const PYTORCH_MODE = { "one": "one", "divided": "ddp", "rounds": "local-sgd", "sections": "pipeline" };
const WARMUP = 5;

// A network beside the benchmarks whose halves take equal work, which a pipeline of two sections
// needs to gain: eight Dense layers of 1,024 units on 1,024 made-up features.
const EVEN = { "dense-8x1024": { "hidden": new Array(8).fill(1024), "batch": 128 } };
const benchmarkOf = (name) => EVEN[name] ?? BENCHMARKS[name];

function samplesOf(name) {
    if (!EVEN[name]) {
        return madeUpSamples(name);
    }
    const pool = Array.from({ "length": EVEN[name].batch }, (_, index) => {
        const y = new Float32Array(10);
        y[index % 10] = 1;
        return { "x": Float32Array.from({ "length": 1024 }, (_, at) => Math.sin(index * 0.37 + at * 0.11)), y };
    });
    return { "shape": [1024], "outputs": 10, "kind": "classes", "train": (count) => Array.from({ "length": count }, (_, index) => pool[index % pool.length]) };
}

function parseOptions(args) {
    const options = { "names": [], "modes": MODES, "frameworks": ["gradweaver", "pytorch"], "threads": 1, "steps": 20, "runs": 3, "period": 8, "microbatches": 4, "json": null, "serve": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--modes" || arg === "--frameworks") {
            options[arg.slice(2)] = args[++index].split(",");
        } else if (["--threads", "--steps", "--runs", "--period", "--microbatches", "--serve"].includes(arg)) {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--json") {
            options.json = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else {
            options.names.push(arg);
        }
    }
    options.names = options.names.length > 0 ? options.names : ["mnist", "mnist-cnn", "cifar10-cnn", "dense-8x1024"];
    return options;
}

/**
 * A benchmark's network as tests/bench/shared/gradweaver.mjs builds it, its layers named, and which of
 * them the first section holds: the first half (rounded up) of the layers with weights but the
 * scores, and the pooling and flattening after them, as distributed_reference.py cuts PyTorch's.
 */
function networkOf(benchmark, samples) {
    const { layers } = gw;
    const input = new layers.Input({ "shape": samples.shape });
    const named = [];
    let last = input;
    const add = (layer, weighted) => {
        named.push({ "name": layer.name, weighted });
        last = layer.connect(last);
    };
    (benchmark.filters ?? []).forEach((filters, index) => {
        add(new layers.Conv2D({ "name": `conv${index}`, filters, "kernelSize": 3, "padding": "same", "activation": "relu" }), true);
        add(new layers.MaxPooling2D({ "name": `pool${index}` }), false);
    });
    if (benchmark.filters) {
        add(new layers.Flatten({ "name": "flatten" }), false);
    }
    benchmark.hidden.forEach((units, index) => add(new layers.Dense({ "name": `dense${index}`, units, "activation": "relu" }), true));
    add(new layers.Dense({ "name": "scores", "units": samples.outputs }), true);
    const weighted = named.filter((each) => each.weighted).length - 1;
    let seen = 0;
    const first = [];
    for (const { name, weighted: has } of named) {
        if (has && seen === Math.ceil(weighted / 2)) {
            break;
        }
        seen += has ? 1 : 0;
        first.push(name);
    }
    return { input, "output": last, "first": first, "second": named.map((each) => each.name).filter((name) => !first.includes(name)) };
}

// Milliseconds per batch of `mode` on the resources, the median of `runs` timed passes.
async function timeGradWeaver(name, mode, local, remote, options) {
    const benchmark = benchmarkOf(name);
    const { batch } = benchmark;
    const samples = samplesOf(name);
    const { input, output, first, second } = networkOf(benchmark, samples);
    const layersOf = (names, id) => Object.fromEntries(names.map((each) => [each, id]));
    const distribution = {
        "one": undefined,
        "divided": undefined,
        "rounds": { "mode": "replicas", "syncEvery": options.period },
        "sections": { "mode": "sections", "layers": { ...layersOf(first, local), ...layersOf(second, remote) }, "microbatches": options.microbatches }
    }[mode];
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
        "resources": mode === "one" ? [local] : [local, remote], ...(distribution ? { distribution } : {})
    });
    try {
        const cacheMemory = mode === "one" ? 0 : { "remote": "2GB" };
        const set = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, samples.shape), "y": new gw.data.Tensor(y, [10]) }), { batch, cacheMemory });
        set.add(...samples.train(options.steps * batch));
        // Epochs before the timed ones: the steps compile, the other process keeps the samples, and
        // in rounds the measured speeds settle.
        await model.fit(set, { "epochs": Math.max(1, Math.ceil(WARMUP / options.steps)) + (mode === "one" ? 0 : 2) });
        const times = [];
        for (let run = 0; run < options.runs; run++) {
            const start = performance.now();
            await model.fit(set, { "epochs": 1 });
            times.push((performance.now() - start) / options.steps);
        }
        times.sort((a, b) => a - b);
        return { "msPerBatch": times[Math.floor(times.length / 2)], "report": model.distribution() };
    } finally {
        await model.dispose();
    }
}

// PyTorch's time of `mode`, from distributed_reference.py: { msPerBatch } or { error }.
async function timePyTorch(python, name, mode, options, port) {
    const benchmark = benchmarkOf(name);
    const samples = samplesOf(name);
    const spec = { benchmark, "shape": samples.shape, "outputs": samples.outputs, "mode": PYTORCH_MODE[mode], "threads": options.threads, "steps": options.steps, "warmup": WARMUP, "runs": options.runs, "period": options.period, "microbatches": options.microbatches, port };
    const { lines, problem } = await linesOf(python, [path.join(import.meta.dirname, "distributed_reference.py"), JSON.stringify(spec)]);
    return lines.at(-1) ?? { "error": problem };
}

// The other process: this script with --serve, which offers a resource and says its port.
async function otherProcess(options) {
    const child = spawn(process.execPath, [import.meta.filename, "--serve", "0", "--threads", String(options.threads)], { "stdio": ["ignore", "pipe", "inherit"] });
    const port = await new Promise((resolve, reject) => {
        child.stdout.on("data", (chunk) => {
            const found = /port (\d+)/.exec(String(chunk));
            if (found) {
                resolve(Number(found[1]));
            }
        });
        child.once("exit", (code) => reject(new Error(`the other process ended (${code})`)));
    });
    const socket = net.connect({ "host": "127.0.0.1", port });
    await new Promise((resolve, reject) => socket.once("connect", resolve).once("error", reject));
    socket.setNoDelay(true);
    const transport = socketTransport(socket);
    const channel = new gw.backend.Channel({ "send": (bytes) => transport.send(framed(GRADWEAVER, bytes)) });
    transport.onMessage = (bytes) => channel.receive(bytes.subarray(1));
    return { channel, "end": () => (socket.end(), child.kill()) };
}

async function compare(options) {
    const python = options.frameworks.includes("pytorch") ? findPython(["torch"], "pytorch") : { "python": null, "problem": "not asked for" };
    console.log(`${process.platform} ${process.arch}, Node ${process.version}; each process on ${options.threads} CPU thread(s), joined over TCP on localhost; ${options.steps} timed steps, the median of ${options.runs} passes; rounds of ${options.period}, ${options.microbatches} parts in sections`);
    if (!python.python) {
        console.log(`PyTorch: not measured (${python.problem})`);
    }
    const other = options.frameworks.includes("gradweaver") ? await otherProcess(options) : null;
    const local = await gw.backend.addResource({ "backend": "wasm", ...threadsOf({ "backend": "wasm", "threads": options.threads }) });
    const remote = other ? await gw.backend.addResource({ "backend": "remote", "options": { "channel": other.channel, "resource": "offered" } }) : null;
    const rows = [];
    let port = 29600;
    for (const name of options.names) {
        console.log(`\n${name} (batch ${benchmarkOf(name).batch})\nmode        GradWeaver ms   ×      PyTorch ms   ×`);
        const base = {};
        for (const mode of options.modes) {
            const ours = other ? await timeGradWeaver(name, mode, local, remote, options) : null;
            const theirs = python.python ? await timePyTorch(python.python, name, mode, options, port++) : null;
            base.ours ??= ours?.msPerBatch;
            base.theirs ??= theirs?.msPerBatch;
            const cell = (ms, one) => (ms === undefined ? "—".padStart(16) : `${ms.toFixed(1).padStart(10)} ${(one / ms).toFixed(2).padStart(5)}`);
            console.log(`${mode.padEnd(10)}${cell(ours?.msPerBatch, base.ours)}  ${cell(theirs?.msPerBatch, base.theirs)}${theirs?.error ? `  PyTorch: ${theirs.error}` : ""}`);
            rows.push({ name, mode, "gradweaver": ours?.msPerBatch ?? null, "pytorch": theirs?.msPerBatch ?? null, "pytorchVersion": theirs?.version ?? null, "report": ours?.report ?? null });
        }
    }
    if (options.json) {
        await writeFile(options.json, JSON.stringify({ "date": new Date().toISOString(), "platform": `${process.platform} ${process.arch}`, "node": process.version, ...options, rows }, null, 4));
    }
    if (remote) {
        await gw.backend.removeResource(remote);
    }
    await gw.backend.removeResource(local);
    other?.end();
}

const options = parseOptions(process.argv.slice(2));
if (options.serve !== null) {
    const server = net.createServer((socket) => {
        socket.setNoDelay(true);
        socket.on("error", () => {});
        offer(gw, socketTransport(socket), { "backend": "wasm", "threads": options.threads }).then(({ channel, resource }) => socket.on("close", () => {
            channel.close("the trainer left");
            gw.backend.removeResource(resource);
            server.close();
        }));
    }).listen(options.serve, "127.0.0.1", () => console.log(`offering on port ${server.address().port}`));
} else {
    await compare(options);
}
