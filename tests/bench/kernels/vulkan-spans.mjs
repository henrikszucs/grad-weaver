// Where a "vulkan" prediction's or training step's time goes between the host and the GPU
// (docs/plans/done/2026-12-22-vulkan-time-between-kernels.md): a benchmark of workloads.mjs predicts
// (one sample, then the benchmark's batch) and trains, and for each call or step this prints its
// time by the clock; the GPU's busy time, from a timestamp at the start and the end of each command
// buffer and none between (the union of those spans), and its idle time from the first span's start
// to the last's end; the dispatches, barriers and submits; how long after its call the device's
// submit() resolved; and the host's calls into Vulkan by function (vulkan-stamps.mjs wraps the
// driver). With --backends vulkan,cuda, "cuda" beside it: the clock, its dispatches, its submit()
// and its calls into CUDA (no spans). Untrained models, as inference.mjs's: speed does not depend
// on the values. 50 predictions, or two epochs of training, before each measurement.
//
//   node tests/bench/kernels/vulkan-spans.mjs                     the eight benchmarks on "vulkan"
//   node tests/bench/kernels/vulkan-spans.mjs shakespeare mnist-cnn --backends vulkan,cuda
//   node tests/bench/kernels/vulkan-spans.mjs --calls 300 --steps 60 --top 9
//
// It runs the sources (src/), in Node 26.9 or later. A benchmark whose dataset is missing is skipped.

import gw from "../../../src/index.js";
import { CudaDevice } from "../../../src/backend/cuda/device/index.js";
import { openDriver as openCuda } from "../../../src/backend/cuda/driver/index.js";
import { VulkanDevice } from "../../../src/backend/vulkan/device/index.js";
import { physicalDeviceFor } from "../../../src/backend/vulkan/device/instance.js";
import { openDriver as openVulkan } from "../../../src/backend/vulkan/driver/index.js";
import { isDownloaded } from "../../../datasets/index.mjs";
import { modelOf, trainingSets } from "../shared/gradweaver.mjs";
import { BENCHMARKS, samplesOf, WARMUP } from "../shared/workloads.mjs";
import { countCuda, countDevices, counts, stampVulkan, startCounting, stopCounting } from "./vulkan-stamps.mjs";

const PREDICTION_WARMUP = 50;

function parse(argv) {
    const options = { "names": [], "backends": ["vulkan"], "calls": 300, "steps": 60, "top": 6 };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends") {
            options.backends = argv[++index].split(",");
        } else if (arg === "--calls" || arg === "--steps" || arg === "--top") {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg.startsWith("--") || !BENCHMARKS[arg]) {
            throw new Error(`Unknown option or benchmark ${arg}. The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        } else {
            options.names.push(arg);
        }
    }
    return options;
}

// Prints what was counted over `count` calls or steps that took `wall` ms; `spans`: the GPU's
// busy time on "vulkan" (stampVulkan()'s), or undefined.
function report(label, backend, wall, count, top, spans) {
    stopCounting();
    const per = (value, digits = 3) => (value / count).toFixed(digits);
    const rows = [...counts.functions].sort((a, b) => b[1].ms - a[1].ms);
    const of = (name) => counts.functions.get(name)?.calls ?? 0;
    const gpu = spans?.();
    const gpuText = gpu ? ` | the GPU busy ${per(gpu.busy)} (${(100 * gpu.busy / wall).toFixed(0)}%), idle between its spans ${per(gpu.span - gpu.busy)}` : "";
    const work = backend === "vulkan" ? `, ${per(of("vkCmdPipelineBarrier"), 1)} barriers, ${per(of("vkQueueSubmit"), 1)} submits` : "";
    console.log(`  ${backend}, ${label}: ${per(wall)} ms by the clock${gpuText} | ${per(counts.dispatches, 1)} dispatches${work} | submit() resolved ${per(counts.submitMs)} ms after its call`);
    const into = rows.reduce((sum, [, { ms }]) => sum + ms, 0);
    const listed = rows.slice(0, top).map(([name, { calls, ms }]) => `${name} ${per(calls, 1)} × ${(1000 * ms / calls).toFixed(2)} µs`);
    console.log(`      into ${backend === "vulkan" ? "Vulkan" : "CUDA"} ${per(into)} ms in ${per(rows.reduce((sum, [, { calls }]) => sum + calls, 0), 1)} calls: ${listed.join(", ")}`);
}

async function measure(name, backend, options, spans) {
    const benchmark = BENCHMARKS[name];
    const samples = await samplesOf(benchmark);
    const size = samples.shape.reduce((a, b) => a * b, 1);
    const ints = samples.kind === "tokens" ? { "dtype": "int32" } : {};
    const inputs = samples.kind === "tokens" ? new Int32Array(benchmark.batch * size) : new Float32Array(benchmark.batch * size);
    samples.test.slice(0, benchmark.batch).forEach(({ x }, index) => inputs.set(x, index * size));
    const resource = await gw.backend.addResource({ backend });
    const model = await modelOf(gw, benchmark, samples, resource);
    try {
        for (const batch of [1, benchmark.batch]) {
            const call = async () => {
                const x = new gw.data.Tensor(inputs.subarray(0, batch * size), [batch, ...samples.shape], ints);
                const scores = await model.predict(x);
                await scores.data();
                x.dispose();
                scores.dispose();
            };
            for (let k = 0; k < PREDICTION_WARMUP; k++) {
                await call();
            }
            startCounting();
            const begun = performance.now();
            for (let k = 0; k < options.calls; k++) {
                await call();
            }
            report(`a prediction of ${batch}`, backend, performance.now() - begun, options.calls, options.top, spans);
        }
        const datasets = trainingSets(gw, benchmark, samples, options.steps + WARMUP);
        await model.fit(datasets[0], { "epochs": 1 });
        await model.fit(datasets[1], { "epochs": 1 });
        startCounting();
        const begun = performance.now();
        await model.fit(datasets[1], { "epochs": 1 });
        report("a training step", backend, performance.now() - begun, options.steps, options.top, spans);
    } finally {
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
}

const options = parse(process.argv.slice(2));
const spansOf = {};
countDevices(VulkanDevice, CudaDevice);
if (options.backends.includes("vulkan")) {
    const driver = await openVulkan();
    if (driver.missing) {
        throw new Error(`The "vulkan" backend cannot run here: ${driver.missing}.`);
    }
    const { physical } = await physicalDeviceFor(undefined);
    spansOf.vulkan = stampVulkan(driver, physical.limits.timestampPeriod);
}
if (options.backends.includes("cuda")) {
    const driver = await openCuda();
    if (driver.missing) {
        throw new Error(`The "cuda" backend cannot run here: ${driver.missing}.`);
    }
    countCuda(driver);
}
for (const name of options.names.length > 0 ? options.names : Object.keys(BENCHMARKS)) {
    if (!(await isDownloaded(BENCHMARKS[name].dataset))) {
        console.log(`${name}: its dataset is not downloaded (npm run dependency -- --datasets); skipped.`);
        continue;
    }
    console.log(`${name} (batch ${BENCHMARKS[name].batch}): ms a call or a step`);
    for (const backend of options.backends) {
        await measure(name, backend, options, spansOf[backend]);
    }
}
