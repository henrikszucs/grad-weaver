// Where a training step of the zoo's networks spends its GPU time, kernel by kernel, on "cuda" or
// "vulkan" (docs/plans/done/2026-12-21-zoo-gaps-and-float32.md, step 1): the networks of networks.mjs,
// a step of their batch after a few to warm up, each dispatch timed by the device as
// large-clock.mjs --kernels times the large networks' ("cuda"'s events overstate small kernels,
// "vulkan"'s timestamps do not), grouped by kernel: how many, how many under 5 µs, their GPU time
// and its share of the step's. The step's time by the clock is zoo.mjs's.
//
//   node tests/bench/zoo/zoo-kernels.mjs convnext-tiny gcn lstm   these networks (default: all)
//   --backends cuda,vulkan (default cuda), --precisions float32,bfloat16 (default both),
//   --top 12 (the kernels shown, the most GPU time first)
//
// It runs the sources (src/), in Node 26.9 or later.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { NETWORKS } from "./networks.mjs";

function parse(argv) {
    const options = { "names": [], "backends": ["cuda"], "precisions": ["float32", "bfloat16"], "top": 12 };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends" || arg === "--precisions") {
            options[arg.slice(2)] = argv[++index].split(",");
        } else if (arg === "--top") {
            options.top = Number(argv[++index]);
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// A dataset of one batch of `network`'s made-up samples.
function batchOf(network) {
    const sample = network.sample(gw);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": network.batch });
    dataset.add(...Array.from({ "length": network.batch }, (_, index) => index));
    return dataset;
}

// A step's dispatches by kernel: [kernel, count, under 5 µs, GPU ms], the most GPU time first.
async function kernelsOf(model, network, dispatches) {
    const dataset = batchOf(network);
    for (let k = 0; k < 4; k++) {
        await model.fit(dataset, { "epochs": 1 });
    }
    dispatches.length = 0;
    await model.fit(dataset, { "epochs": 1 });
    const by = new Map();
    for (const { label, ms } of dispatches) {
        const kernel = label?.kernel ?? "(no label)";
        const row = by.get(kernel) ?? [0, 0, 0];
        by.set(kernel, [row[0] + 1, row[1] + (ms < 0.005 ? 1 : 0), row[2] + ms]);
    }
    return [...by].map(([kernel, row]) => [kernel, ...row]).sort((a, b) => b[3] - a[3]);
}

const options = parse(process.argv.slice(2));
for (const backend of options.backends) {
    if (!(await gw.backend.isAvailable(backend))) {
        console.log(`"${backend}" is not available here`);
        continue;
    }
    for (const name of options.names) {
        const network = NETWORKS[name];
        for (const precision of options.precisions) {
            const resource = await gw.backend.addResource({ backend });
            const dispatches = [];
            // Before the model, so that its plans label their dispatches.
            getResource(resource).device.timing = { "record": (label, ms) => dispatches.push({ label, ms }) };
            try {
                const model = await network.create(gw, { "resources": [resource], "compile": precision === "float32" ? undefined : { precision } });
                try {
                    const kernels = await kernelsOf(model, network, dispatches);
                    const total = kernels.reduce((sum, row) => sum + row[3], 0);
                    const count = kernels.reduce((sum, row) => sum + row[1], 0);
                    console.log(`${name} ${precision} on "${backend}", batch ${network.batch}: a step's ${count} dispatches, ${kernels.reduce((sum, row) => sum + row[2], 0)} under 5 us, ${total.toFixed(2)} ms of GPU`);
                    for (const [kernel, many, small, ms] of kernels.slice(0, options.top)) {
                        console.log(`  ${ms.toFixed(2).padStart(8)} ms ${(100 * ms / total).toFixed(1).padStart(5)}%  ${String(many).padStart(5)} (${small} small)  ${kernel}`);
                    }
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
