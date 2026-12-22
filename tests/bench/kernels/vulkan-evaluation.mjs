// An evaluation's step beside a training step's on "vulkan" and "cuda" (step 5 of
// docs/plans/done/2026-12-22-vulkan-time-between-kernels.md): a benchmark of workloads.mjs trains for an
// epoch and evaluates the same batches, and for each this prints a step's time by the clock; on
// "vulkan" the GPU's busy time (a timestamp at the start and the end of each command buffer: the
// union of those spans) and its idle time between them, the dispatches, barriers and submits,
// how long after its call the device's submit() resolved, and the host's calls into Vulkan by
// function (vulkan-stamps.mjs wraps the driver); on "cuda" the clock, its dispatches, its submit()
// and its calls into CUDA. Steps follow each other as in a fit() or an evaluate() without a
// callback after every batch: a step's losses are read while the next one runs (src/model/pass.js).
// The two kinds alternate, --runs times each. Untrained models: speed does not depend on the
// values.
//
//   node tests/bench/kernels/vulkan-evaluation.mjs                    the eight benchmarks, "vulkan" and "cuda"
//   node tests/bench/kernels/vulkan-evaluation.mjs mnist-cnn shakespeare --backends vulkan
//   node tests/bench/kernels/vulkan-evaluation.mjs --steps 60 --runs 2 --top 9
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

function parse(argv) {
    const options = { "names": [], "backends": ["vulkan", "cuda"], "steps": 60, "runs": 2, "top": 6 };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends") {
            options.backends = argv[++index].split(",");
        } else if (arg === "--steps" || arg === "--runs" || arg === "--top") {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg.startsWith("--") || !BENCHMARKS[arg]) {
            throw new Error(`Unknown option or benchmark ${arg}. The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        } else {
            options.names.push(arg);
        }
    }
    return options;
}

// Prints what was counted over `steps` steps that took `wall` ms; `spans`: the GPU's busy time on
// "vulkan" (stampVulkan()'s), or undefined.
function report(label, backend, wall, steps, top, spans) {
    stopCounting();
    const per = (value, digits = 3) => (value / steps).toFixed(digits);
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
    const resource = await gw.backend.addResource({ backend });
    const model = await modelOf(gw, benchmark, samples, resource);
    const datasets = trainingSets(gw, benchmark, samples, options.steps + WARMUP);
    try {
        // Compiled and planned, and the GPU at its clocks, before anything is timed.
        await model.fit(datasets[0], { "epochs": 1 });
        await model.fit(datasets[1], { "epochs": 1 });
        await model.evaluate(datasets[1]);
        const kinds = [
            ["a training step", () => model.fit(datasets[1], { "epochs": 1 })],
            ["an evaluation's step", () => model.evaluate(datasets[1])]
        ];
        for (let run = 0; run < options.runs; run++) {
            for (const [label, pass] of kinds) {
                startCounting();
                const begun = performance.now();
                await pass();
                report(label, backend, performance.now() - begun, options.steps, options.top, spans);
            }
        }
    } finally {
        datasets.forEach((dataset) => dataset.dispose());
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
    console.log(`${name} (batch ${BENCHMARKS[name].batch}): ms a step`);
    for (const backend of options.backends) {
        await measure(name, backend, options, spansOf[backend]);
    }
}
