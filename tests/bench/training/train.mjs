// Measures how fast GradWeaver trains, on every backend this machine has: fixed models on real
// datasets (workloads.mjs: networks of Dense layers, convolutional networks for images, and a
// Transformer on text), for a fixed number of steps each. Reports the time per step (leaving out
// the first steps, which compile the kernels), the samples per second, the planned peak memory of
// a training step, and how well the model does afterwards, which shows that it really trained.
// compare.mjs runs the same models in PyTorch, TensorFlow and TensorFlow.js too.
//
//   npm run bench                           every benchmark on every backend (builds first)
//   npm run bench -- mnist mnist-cnn        only these benchmarks
//   npm run bench -- --backend webgpu       only these backends (comma-separated)
//   npm run bench -- --steps 300            steps per benchmark (default 100)
//   npm run bench -- --runs 3               timed passes over the steps; their median counts
//   npm run bench -- --threads 8            threads of the CPU backends, "js" and "wasm" (default 1)
//   npm run bench -- --json results.json    also writes the results as JSON
//
// It runs the built library (dist/), as users get it. The datasets come from datasets/, which
// npm run dependency fills; a benchmark whose dataset is missing is skipped.

import { writeFile } from "node:fs/promises";
import os from "node:os";
import gw from "gradweaver";
import { isDownloaded } from "../../../datasets/index.mjs";
import { measure } from "../shared/gradweaver.mjs";
import { BENCHMARKS, describeResult, samplesOf, WARMUP } from "../shared/workloads.mjs";

const BACKENDS = ["js", "wasm", "webgpu", "vulkan", "cuda"];
const CPU = new Set(["js", "wasm"]);

function parseOptions(args) {
    /** @type {{ names: string[], backends: string[] | null, steps: number, runs: number, threads: number, json: string | null }} */
    const options = { "names": [], "backends": null, "steps": 100, "runs": 1, "threads": 1, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--backend") {
            options.backends = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--steps" || arg === "--runs" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--json") {
            options.json = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else {
            options.names.push(arg);
        }
    }
    if (!Number.isInteger(options.steps) || options.steps <= WARMUP) {
        throw new Error(`--steps must be a whole number above ${WARMUP}.`);
    }
    if (!Number.isInteger(options.runs) || options.runs < 1) {
        throw new Error("--runs must be a whole number of at least 1.");
    }
    for (const name of options.names) {
        if (!BENCHMARKS[name]) {
            throw new Error(`There is no benchmark "${name}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        }
    }
    return options;
}

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(BENCHMARKS);
const backends = [];
for (const name of options.backends ?? BACKENDS) {
    if (await gw.backend.isAvailable(name)) {
        backends.push(name);
    } else {
        console.log(`The "${name}" backend is not available here; it is left out.`);
    }
}

const cpus = os.cpus();
const environment = {
    "library": gw.version,
    "node": process.version,
    "platform": `${process.platform} ${process.arch}`,
    "cpu": `${cpus[0]?.model.trim() ?? "unknown"} (${cpus.length} threads)`,
    "date": new Date().toISOString()
};
console.log(`GradWeaver ${environment.library}, Node ${environment.node}, ${environment.platform}, ${environment.cpu}`);
console.log(`${options.steps} steps per benchmark, the first ${WARMUP} not timed${options.runs > 1 ? `, the median of ${options.runs} runs` : ""}\n`);

const columns = ["benchmark", "backend", "ms/step", "samples/s", "peak memory", "result"];
const widths = [20, 8, 9, 11, 13, 22];
const line = (values) => values.map((value, index) => (index < 2 ? String(value).padEnd(widths[index]) : String(value).padStart(widths[index]))).join("  ");
console.log(line(columns));

const results = [];
for (const name of names) {
    const benchmark = BENCHMARKS[name];
    if (!(await isDownloaded(benchmark.dataset))) {
        console.log(line([name, "", "", "", "", `no dataset ${benchmark.dataset}`]));
        continue;
    }
    const samples = await samplesOf(benchmark);
    for (const backend of backends) {
        const resource = await gw.backend.addResource({ backend, ...(CPU.has(backend) ? { "options": { "threads": options.threads } } : {}) });
        try {
            const measured = await measure(gw, benchmark, samples, resource, options);
            const threads = CPU.has(backend) ? { "threads": options.threads } : {};
            results.push({ "benchmark": name, backend, ...threads, "steps": options.steps, ...measured });
            console.log(line([
                name,
                CPU.has(backend) && options.threads > 1 ? `${backend} (${options.threads} threads)` : backend,
                measured.msPerStep.toFixed(2),
                Math.round(measured.samplesPerSecond).toLocaleString("en"),
                `${(measured.peakMemory / 1048576).toFixed(1)} MB`,
                describeResult(measured.result)
            ]));
        } finally {
            await gw.backend.removeResource(resource);
        }
    }
}

if (options.json) {
    await writeFile(options.json, `${JSON.stringify({ environment, "steps": options.steps, "runs": options.runs, "warmup": WARMUP, results }, null, 4)}\n`);
    console.log(`\nThe results are in ${options.json}.`);
}
