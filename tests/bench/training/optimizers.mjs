// Measures what an optimizer costs in a training step: each benchmark model of workloads.mjs
// trained with SGD (with momentum), RMSprop and Adagrad beside the benchmark's own (Adam, AdamW
// for the Transformer), on every backend this machine has. Every update is element-wise and
// fuses into one loop or shader per variable, so a step should cost what Adam's does or less.
// Reports the time per step (leaving out the first steps, which compile the kernels), the ratio
// to the benchmark's own optimizer, and how well the model does afterwards.
//
//   node tests/bench/training/optimizers.mjs                         every benchmark, every backend
//   node tests/bench/training/optimizers.mjs mnist cifar10-cnn       only these benchmarks
//   node tests/bench/training/optimizers.mjs --backend js,wasm       only these backends
//   node tests/bench/training/optimizers.mjs --optimizers sgd,adam   only these optimizers
//   node tests/bench/training/optimizers.mjs --steps 100 --runs 3    steps per run (default 60), timed runs
//   node tests/bench/training/optimizers.mjs --threads 8             threads of "js" and "wasm" (default 1)
//
// It runs the built library (dist/; npm run build first). The datasets come from datasets/, which
// npm run dependency fills; a benchmark whose dataset is missing is skipped.

import os from "node:os";
import gw from "gradweaver";
import { isDownloaded } from "../../../datasets/index.mjs";
import { measure } from "../shared/gradweaver.mjs";
import { BENCHMARKS, describeResult, samplesOf, WARMUP } from "../shared/workloads.mjs";

const BACKENDS = ["js", "wasm", "webgpu"];
const CPU = new Set(["js", "wasm"]);

// The optimizers, with the learning rates the models train well with; "adam" is the benchmark's
// own optimizer (undefined: measure() keeps it).
const OPTIMIZERS = {
    "adam": () => undefined,
    "sgd": () => new gw.optimizers.SGD({ "learningRate": 0.01, "momentum": 0.9 }),
    "rmsprop": () => new gw.optimizers.RMSprop({ "learningRate": 0.001 }),
    "adagrad": () => new gw.optimizers.Adagrad({ "learningRate": 0.01 })
};

function parseOptions(args) {
    /** @type {{ names: string[], backends: string[] | null, optimizers: string[], steps: number, runs: number, threads: number }} */
    const options = { "names": [], "backends": null, "optimizers": Object.keys(OPTIMIZERS), "steps": 60, "runs": 1, "threads": 1 };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--backend" || arg === "--optimizers") {
            options[arg === "--backend" ? "backends" : "optimizers"] = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--steps" || arg === "--runs" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else {
            options.names.push(arg);
        }
    }
    if (!Number.isInteger(options.steps) || options.steps <= WARMUP) {
        throw new Error(`--steps must be a whole number above ${WARMUP}.`);
    }
    for (const name of options.names) {
        if (!BENCHMARKS[name]) {
            throw new Error(`There is no benchmark "${name}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        }
    }
    for (const name of options.optimizers) {
        if (!OPTIMIZERS[name]) {
            throw new Error(`There is no optimizer "${name}" here. The optimizers: ${Object.keys(OPTIMIZERS).join(", ")}.`);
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
console.log(`GradWeaver ${gw.version}, Node ${process.version}, ${process.platform} ${process.arch}, ${cpus[0]?.model.trim() ?? "unknown"} (${cpus.length} threads)`);
console.log(`${options.steps} steps per run, the first ${WARMUP} not timed${options.runs > 1 ? `, the median of ${options.runs} runs` : ""}\n`);

const widths = [20, 18, 9, 9, 8, 22];
const line = (values) => values.map((value, index) => (index < 3 ? String(value).padEnd(widths[index]) : String(value).padStart(widths[index]))).join("  ");
console.log(line(["benchmark", "backend", "optimizer", "ms/step", "vs own", "result"]));

for (const name of names) {
    const benchmark = BENCHMARKS[name];
    if (!(await isDownloaded(benchmark.dataset))) {
        console.log(line([name, "", "", "", "", `no dataset ${benchmark.dataset}`]));
        continue;
    }
    const samples = await samplesOf(benchmark);
    for (const backend of backends) {
        const label = CPU.has(backend) && options.threads > 1 ? `${backend} (${options.threads} threads)` : backend;
        let own = null;
        for (const optimizer of options.optimizers) {
            const resource = await gw.backend.addResource({ backend, ...(CPU.has(backend) ? { "options": { "threads": options.threads } } : {}) });
            try {
                const measured = await measure(gw, benchmark, samples, resource, { "steps": options.steps, "runs": options.runs, "optimizer": OPTIMIZERS[optimizer]() });
                if (optimizer === "adam") {
                    own = measured.msPerStep;
                }
                const ratio = own === null ? "" : `${(measured.msPerStep / own).toFixed(2)}×`;
                const shown = optimizer === "adam" ? (benchmark.transformer ? "adamw" : "adam") : optimizer;
                console.log(line([name, label, shown, measured.msPerStep.toFixed(2), ratio, describeResult(measured.result)]));
            } finally {
                await gw.backend.removeResource(resource);
            }
        }
    }
}
