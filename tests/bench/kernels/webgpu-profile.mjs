// Where a prediction's (or a training step's) time goes on WebGPU, in Node: builds a benchmark of
// workloads.mjs on a GPUDevice made with "timestamp-query" (the `device` option), times each
// dispatch of the timed calls on the GPU through the device's `timing` (each dispatch then has a
// compute pass of its own, which costs a little), and prints, per call, its time, the GPU's time
// over all dispatches and their count, then the steps of the plan that took the most GPU time (a
// step of the plan's description: its kernel, op, dtype and layer), and the same
// summed per kernel. The models are untrained, as inference.mjs's: speed does not depend on the
// values. The counterpart for WebGL in a browser is browser-profile.mjs. With --backend wasm or js,
// it times each step of a CPU backend's plan on the host instead (a step on threads until they
// are done), through the device's `timing` too; with --backend vulkan, the dispatches of the
// "vulkan" backend on the GPU (its timestamps).
//
//   node tests/bench/kernels/webgpu-profile.mjs cifar10                  predictions at the benchmark's batch and 1
//   node tests/bench/kernels/webgpu-profile.mjs mnist-cnn --batches 128  only these batch sizes
//   node tests/bench/kernels/webgpu-profile.mjs shakespeare --train      training steps instead
//   node tests/bench/kernels/webgpu-profile.mjs cifar10 --calls 50 --top 30
//   node tests/bench/kernels/webgpu-profile.mjs cifar10 --kernels matmul=webgpu.matmul.tiled
//                                             forces kernels (comma-separated op=kernel), to compare
//   node tests/bench/kernels/webgpu-profile.mjs cifar10 --backend wasm --threads 8   the CPU's steps
//   node tests/bench/kernels/webgpu-profile.mjs cifar10 --backend vulkan   the "vulkan" backend's dispatches
//
// It runs the sources (src/). A benchmark whose dataset is missing is skipped.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { findGPU } from "../../../src/backend/webgpu/adapters.js";
import { isDownloaded } from "../../../datasets/index.mjs";
import { modelOf, trainingSets } from "../shared/gradweaver.mjs";
import { BENCHMARKS, samplesOf, WARMUP } from "../shared/workloads.mjs";

function parseOptions(args) {
    const options = { "names": [], "batches": null, "train": false, "calls": 30, "top": 20, "kernels": {}, "backend": "webgpu", "threads": 1 };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--batches") {
            options.batches = (args[++index] ?? "").split(",").map(Number);
        } else if (arg === "--backend") {
            options.backend = args[++index];
        } else if (arg === "--calls" || arg === "--top" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--train") {
            options.train = true;
        } else if (arg === "--kernels") {
            options.kernels = Object.fromEntries((args[++index] ?? "").split(",").map((pair) => pair.split("=")));
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (!BENCHMARKS[arg]) {
            throw new Error(`There is no benchmark "${arg}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        } else {
            options.names.push(arg);
        }
    }
    return options;
}

// WebGPU's flags, from its specification (Node has no globals of them).
const USAGE = { "MAP_READ": 0x1, "COPY_SRC": 0x4, "COPY_DST": 0x8, "QUERY_RESOLVE": 0x200 };
const MAP_READ = 0x1;

// The timing of a device's dispatches: a query set of two timestamps a dispatch, resolved into a
// buffer at each submit and copied to a staging buffer, read once the calls are done.
class Timing {
    label = "(no label)";
    #gpu;
    #querySet;
    #resolved;
    #capacity;
    // The labels of the dispatches recorded since the last submit; the submits' staging buffers.
    #labels = [];
    #sent = [];

    constructor(gpu, capacity = 2048) {
        this.#gpu = gpu;
        this.#capacity = capacity;
        this.#querySet = gpu.createQuerySet({ "type": "timestamp", "count": 2 * capacity });
        this.#resolved = gpu.createBuffer({ "size": 16 * capacity, "usage": USAGE.QUERY_RESOLVE | USAGE.COPY_SRC });
    }

    writes() {
        const at = this.#labels.length;
        if (at >= this.#capacity) {
            throw new Error(`More than ${this.#capacity} dispatches in one submit.`);
        }
        this.#labels.push(this.label);
        return { "querySet": this.#querySet, "beginningOfPassWriteIndex": 2 * at, "endOfPassWriteIndex": 2 * at + 1 };
    }

    resolve(encoder) {
        const count = this.#labels.length;
        if (count === 0) {
            return;
        }
        encoder.resolveQuerySet(this.#querySet, 0, 2 * count, this.#resolved, 0);
        const staging = this.#gpu.createBuffer({ "size": 16 * count, "usage": USAGE.MAP_READ | USAGE.COPY_DST });
        encoder.copyBufferToBuffer(this.#resolved, 0, staging, 0, 16 * count);
        this.#sent.push({ "labels": this.#labels, staging });
        this.#labels = [];
    }

    // Forgets what was recorded so far (the calls not timed).
    async clear() {
        await this.dispatches();
    }

    // The dispatches sent since the last call: [{ label, ms }].
    async dispatches() {
        const sent = this.#sent;
        this.#sent = [];
        const result = [];
        for (const { labels, staging } of sent) {
            await staging.mapAsync(MAP_READ);
            const stamps = new BigInt64Array(staging.getMappedRange());
            labels.forEach((label, k) => result.push({ label, "ms": Number(stamps[2 * k + 1] - stamps[2 * k]) / 1e6 }));
            staging.unmap();
            staging.destroy();
        }
        return result;
    }
}

// The timing of a CPU device's steps: each step's time on the host.
class HostTiming {
    #steps = [];

    record(label, ms) {
        this.#steps.push({ label, ms });
    }

    async clear() {
        this.#steps = [];
    }

    async dispatches() {
        const steps = this.#steps;
        this.#steps = [];
        return steps;
    }
}

// A resource of the backend whose work is timed, its timing, and what it times ("GPU", "host");
// `close()` removes it.
async function timedResource(gpu, options) {
    if (options.backend !== "webgpu") {
        // "vulkan" times its dispatches on the GPU (backend/vulkan/device/timestamps.js), the CPU's on the host.
        const gpuTimed = options.backend === "vulkan" || options.backend === "cuda";
        const resource = await gw.backend.addResource({ "backend": options.backend, "options": gpuTimed ? {} : { "threads": options.threads } });
        const timing = new HostTiming();
        getResource(resource).device.timing = timing;
        return { resource, timing, "unit": gpuTimed ? "GPU" : "host", "close": () => gw.backend.removeResource(resource) };
    }
    const adapter = await gpu.requestAdapter({ "powerPreference": "high-performance" });
    if (!adapter.features.has("timestamp-query")) {
        throw new Error("This GPU's WebGPU has no \"timestamp-query\".");
    }
    // The limits the backend asks for on a device of its own (index.js), and the features it uses.
    const limits = ["maxBufferSize", "maxStorageBufferBindingSize", "maxStorageBuffersPerShaderStage"];
    const device = await adapter.requestDevice({
        "requiredFeatures": ["timestamp-query", ...(adapter.features.has("shader-f16") ? ["shader-f16"] : [])],
        "requiredLimits": Object.fromEntries(limits.map((limit) => [limit, adapter.limits[limit]]))
    });
    const resource = await gw.backend.addResource({ "backend": "webgpu", device });
    const timing = new Timing(device);
    getResource(resource).device.timing = timing;
    const close = async () => {
        await gw.backend.removeResource(resource);
        device.destroy();
    };
    return { resource, timing, "unit": "GPU", close };
}

// The rows of `dispatches` summed by `key` and divided by `calls`, the largest first.
function summed(dispatches, key, calls) {
    const rows = new Map();
    for (const dispatch of dispatches) {
        const name = key(dispatch.label);
        const row = rows.get(name) ?? { name, "dispatches": 0, "ms": 0 };
        row.dispatches += 1;
        row.ms += dispatch.ms;
        rows.set(name, row);
    }
    return [...rows.values()].map((row) => ({ ...row, "dispatches": row.dispatches / calls, "ms": row.ms / calls })).sort((a, b) => b.ms - a.ms);
}

function print(title, rows, top) {
    console.log(`\n  ${title}`);
    console.log(`  ${"ms/call".padStart(9)} ${"share".padStart(6)} ${"count".padStart(10)}  what`);
    const total = rows.reduce((sum, row) => sum + row.ms, 0);
    for (const row of rows.slice(0, top)) {
        console.log(`  ${row.ms.toFixed(4).padStart(9)} ${`${(100 * row.ms / total).toFixed(1)}%`.padStart(6)} ${String(Math.round(row.dispatches * 100) / 100).padStart(10)}  ${row.name}`);
    }
}

// A step of the plan, as its description gives it ({ op, layer, kernel, dtype }), and its kernel.
const stepOf = (label) => (typeof label === "string" ? label : `${label.kernel} ${label.op} ${label.dtype}${label.layer ? ` (${label.layer})` : ""}`);
const kernelOf = (label) => (typeof label === "string" ? label : label.kernel);

async function profile(gpu, name, options) {
    const benchmark = BENCHMARKS[name];
    const samples = await samplesOf(benchmark);
    const { resource, timing, unit, close } = await timedResource(gpu, options);
    const model = await modelOf(gw, benchmark, samples, resource, Object.keys(options.kernels).length > 0 ? { "kernels": options.kernels } : undefined);
    try {
        const runs = [];
        if (options.train) {
            const [warmup, timed] = trainingSets(gw, benchmark, samples, options.calls + WARMUP);
            await model.fit(warmup, { "epochs": 1 });
            await timing.clear();
            const start = performance.now();
            await model.fit(timed, { "epochs": 1 });
            runs.push({ "what": `training, batch ${benchmark.batch}`, "calls": options.calls, "ms": (performance.now() - start) / options.calls });
        } else {
            for (const batch of options.batches ?? [1, benchmark.batch]) {
                const size = samples.shape.reduce((a, b) => a * b, 1);
                const tokens = samples.kind === "tokens";
                const values = tokens ? Int32Array.from({ "length": batch * size }, (_, k) => (k * 7919) % samples.outputs) : Float32Array.from({ "length": batch * size }, (_, k) => (k % 1000) / 1000);
                const call = async () => {
                    const x = new gw.data.Tensor(values, [batch, ...samples.shape], tokens ? { "dtype": "int32" } : {});
                    const scores = await model.predict(x);
                    await scores.data();
                    x.dispose();
                    scores.dispose();
                };
                for (let k = 0; k < WARMUP; k++) {
                    await call();
                }
                await timing.clear();
                const start = performance.now();
                for (let k = 0; k < options.calls; k++) {
                    await call();
                }
                runs.push({ "what": `prediction, batch ${batch}`, "calls": options.calls, "ms": (performance.now() - start) / options.calls, "dispatches": await timing.dispatches() });
            }
        }
        if (options.train) {
            runs[0].dispatches = await timing.dispatches();
        }
        for (const { what, calls, ms, dispatches } of runs) {
            const gpuMs = dispatches.reduce((sum, dispatch) => sum + dispatch.ms, 0) / calls;
            const where = `${options.backend}${unit === "GPU" ? "" : `, ${options.threads} thread(s)`}`;
            console.log(`\n${name} on ${where}, ${what}: ${ms.toFixed(3)} ms a call (timed), ${unit} ${gpuMs.toFixed(3)} ms over ${(dispatches.length / calls).toFixed(1)} ${unit === "GPU" ? "dispatches" : "steps"} a call`);
            print("by step of the plan", summed(dispatches, stepOf, calls), options.top);
            print("by kernel", summed(dispatches, kernelOf, calls), options.top);
        }
    } finally {
        await model.dispose();
        await close();
    }
}

const options = parseOptions(process.argv.slice(2));
const gpu = options.backend === "webgpu" ? await findGPU() : null;
if (options.backend === "webgpu" && !gpu) {
    throw new Error("No WebGPU here: the webgpu package is needed (npm install).");
}
for (const name of options.names.length > 0 ? options.names : ["cifar10"]) {
    if (!(await isDownloaded(BENCHMARKS[name].dataset))) {
        console.log(`${name}: its dataset is not downloaded (npm run dependency -- --datasets); skipped.`);
        continue;
    }
    await profile(gpu, name, options);
}
