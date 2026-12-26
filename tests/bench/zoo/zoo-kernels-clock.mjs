// Where a training step of the zoo's networks spends its GPU time, kernel by kernel, as
// zoo-kernels.mjs tells it, but with the GPU at its clocks. zoo-kernels.mjs times the one step of a
// fit of one batch after four such fits, between which the GPU idles and drops to a slower power
// state: ConvNeXt-Tiny's bfloat16 step came to 233 ms of GPU time on "vulkan" on 2026-12-26, where
// zoo.mjs timed it at 119 by the clock, and its products to four times their time one at a time
// (large/large-products-clock.mjs). Here the steps are those of long fits, after a warm-up as
// zoo.mjs's, each dispatch timed by the device: a kernel's time and dispatches a step are its
// difference between a fit of --batches batches and one of --batches less --kept, divided by
// --kept, so that what a fit does once (its first step's work, its end's) falls out; the SM's
// clock is read beside (../shared/gpu-clocks.mjs). While it times them, "cuda" launches each
// kernel on its own with events around it (not a step's graph), which overstate the smallest;
// "vulkan" writes timestamps between its dispatches.
//
//   node tests/bench/zoo/zoo-kernels-clock.mjs convnext-tiny --backends cuda,vulkan --precisions bfloat16
//   --batches 24 (the longer fit's), --kept 16 (the steps between the two fits, averaged),
//   --warm-up 8 (seconds), --top 16, --json results.json
//
// It runs the sources (src/), in Node 26.9 or later.

import { writeFile } from "node:fs/promises";
import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { sampleClocks } from "../shared/gpu-clocks.mjs";
import { NETWORKS } from "./networks.mjs";

function parse(argv) {
    const options = { "names": [], "backends": ["cuda"], "precisions": ["bfloat16"], "batches": 24, "kept": 16, "warmUp": 8, "top": 16, "json": null };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends" || arg === "--precisions") {
            options[arg.slice(2)] = argv[++index].split(",");
        } else if (["--batches", "--kept", "--top"].includes(arg)) {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg === "--warm-up") {
            options.warmUp = Number(argv[++index]);
        } else if (arg === "--json") {
            options.json = argv[++index];
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    if (!(options.kept > 0 && options.kept < options.batches)) {
        throw new Error("--kept must be above 0 and below --batches.");
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// A dataset of `count` batches of `network`'s made-up samples.
function datasetOf(network, count) {
    const sample = network.sample(gw);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": network.batch });
    dataset.add(...Array.from({ "length": count * network.batch }, (_, index) => index));
    return dataset;
}

// Each kernel's dispatches and GPU ms of what `dispatches` recorded: Map kernel -> [count, ms].
function byKernel(dispatches) {
    const by = new Map();
    for (const { label, ms } of dispatches) {
        const kernel = label?.kernel ?? "(no label)";
        const [count, total] = by.get(kernel) ?? [0, 0];
        by.set(kernel, [count + 1, total + ms]);
    }
    return by;
}

// A step's kernels at the clocks: { rows: [kernel, dispatches, ms], step, mhz }, the most GPU time
// first, `step` the ms by the clock of a step of the longer fit (timed as it is, kernel by kernel).
async function profile(model, network, timing, clocks, options) {
    const warm = datasetOf(network, 4);
    for (const start = performance.now(); performance.now() - start < options.warmUp * 1000;) {
        await model.fit(warm, { "epochs": 1 });
    }
    const fitOf = async (batches) => {
        const dataset = datasetOf(network, batches);
        timing.dispatches = [];
        const start = performance.now();
        await model.fit(dataset, { "epochs": 1 });
        const end = performance.now();
        return { "by": byKernel(timing.dispatches), start, end, batches };
    };
    const long = await fitOf(options.batches);
    const short = await fitOf(options.batches - options.kept);
    timing.dispatches = null;
    const rows = [...long.by].map(([kernel, [count, ms]]) => {
        const [fewer, less] = short.by.get(kernel) ?? [0, 0];
        return [kernel, (count - fewer) / options.kept, (ms - less) / options.kept];
    }).filter(([, count]) => count > 0).sort((a, b) => b[2] - a[2]);
    return { rows, "step": (long.end - long.start) / long.batches, "mhz": clocks.clockBetween(long.start, long.end) };
}

const options = parse(process.argv.slice(2));
const results = [];
const clocks = sampleClocks();
try {
    for (const backend of options.backends) {
        if (!(await gw.backend.isAvailable(backend))) {
            console.log(`"${backend}" is not available here`);
            continue;
        }
        for (const name of options.names) {
            const network = NETWORKS[name];
            for (const precision of options.precisions) {
                const resource = await gw.backend.addResource({ backend });
                // Before the model, so that its plans label their dispatches; recorded only while a fit is timed.
                const timing = { "dispatches": null };
                getResource(resource).device.timing = { "record": (label, ms) => timing.dispatches?.push({ label, ms }) };
                try {
                    const model = await network.create(gw, { "resources": [resource], "compile": precision === "float32" ? undefined : { precision } });
                    try {
                        const { rows, step, mhz } = await profile(model, network, timing, clocks, options);
                        const total = rows.reduce((sum, row) => sum + row[2], 0);
                        const count = rows.reduce((sum, row) => sum + row[1], 0);
                        console.log(`${name} ${precision} on "${backend}", batch ${network.batch}: a step's ${Math.round(count)} dispatches, ${total.toFixed(2)} ms of GPU; by the clock ${step.toFixed(2)} ms timed so, at ${mhz ?? "?"} MHz`);
                        for (const [kernel, many, ms] of rows.slice(0, options.top)) {
                            console.log(`  ${ms.toFixed(2).padStart(8)} ms ${(100 * ms / total).toFixed(1).padStart(5)}%  ${String(Math.round(many)).padStart(5)}  ${kernel}`);
                        }
                        results.push({ "network": name, backend, precision, "batch": network.batch, "gpu": total, step, mhz, "kernels": rows.map(([kernel, dispatches, ms]) => ({ kernel, dispatches, ms })) });
                    } finally {
                        await model.dispose();
                    }
                } catch (error) {
                    console.log(`${name} ${precision} on "${backend}": ${error.name}: ${String(error.message).split("\n")[0]}`);
                } finally {
                    await gw.backend.removeResource(resource);
                }
            }
        }
    }
} finally {
    clocks.stop();
}
if (options.json !== null) {
    await writeFile(options.json, JSON.stringify({ "date": new Date().toISOString(), options, results }, null, 4));
}
