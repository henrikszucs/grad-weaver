// Times networks far larger than the other benchmarks' (step 2 of
// docs/plans/2026-12-14-first-release.md): how long each takes to build, how long its first
// training step and its first prediction take (they compile), a later step and prediction (the
// median), and the memory: what the plan says a step needs, and what the resource holds after.
// The data is made up; nothing is learned. The networks are in large-networks.mjs.
//
//   node tests/bench/large/large.mjs                         every network on "webgpu", "vulkan", "cuda" and "wasm"
//   node tests/bench/large/large.mjs --networks resnet50     these networks (comma-separated)
//   node tests/bench/large/large.mjs --backends wasm         these backends (comma-separated)
//   node tests/bench/large/large.mjs --threads 8             threads of the CPU backends (default 8)
//   node tests/bench/large/large.mjs --batch 8               samples per step (default: the network's,
//                                                      smaller on a CPU)
//   node tests/bench/large/large.mjs --runs 5                steps and predictions timed (default 5)
//   node tests/bench/large/large.mjs --predict               predictions only: no training step
//
// It uses the sources (src/). A backend the machine lacks is passed over, and a network that
// fails on one is reported with its error, since finding those is what this is for.

import gw from "../../../src/index.js";
import { NETWORKS } from "./large-networks.mjs";

function parse(argv) {
    const options = { "networks": Object.keys(NETWORKS), "backends": ["webgpu", "vulkan", "cuda", "wasm"], "threads": 8, "batch": null, "runs": 5, "predict": false };
    for (let index = 0; index < argv.length; index++) {
        const name = argv[index];
        if (name === "--predict") {
            options.predict = true;
            continue;
        }
        const value = argv[++index];
        if (name === "--networks") {
            options.networks = value.split(",");
        } else if (name === "--backends") {
            options.backends = value.split(",");
        } else if (name === "--threads") {
            options.threads = Number(value);
        } else if (name === "--batch") {
            options.batch = Number(value);
        } else if (name === "--runs") {
            options.runs = Number(value);
        } else {
            throw new Error(`Unknown option ${name}. See the comment at the top of this file.`);
        }
    }
    for (const network of options.networks) {
        if (!NETWORKS[network]) {
            throw new Error(`Unknown network "${network}". There are: ${Object.keys(NETWORKS).join(", ")}.`);
        }
    }
    return options;
}

async function timed(run) {
    const start = performance.now();
    await run();
    return performance.now() - start;
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];
const megabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(0)} MB`;
const seconds = (milliseconds) => `${(milliseconds / 1000).toFixed(2)} s`;

// One network on one resource: the lines of its report.
async function measure(name, resource, cpu, options) {
    const network = NETWORKS[name];
    const batch = options.batch ?? (cpu ? network.cpuBatch : network.batch);
    let model;
    const build = await timed(async () => {
        model = await network.create(resource);
    });
    const summary = model.summary();
    console.log(`  ${(summary.parameters / 1e6).toFixed(1)} M parameters, ${summary.layers.length} layers, batch ${batch}; built in ${seconds(build)}`);
    try {
        const sample = network.sample();
        if (!options.predict) {
            const dataset = new gw.data.Dataset(async () => network.sample(), { batch });
            dataset.add(...Array.from({ "length": batch }, (_, index) => index));
            const first = await timed(() => model.fit(dataset, { "epochs": 1 }));
            const steps = [];
            for (let run = 0; run < options.runs; run++) {
                steps.push(await timed(() => model.fit(dataset, { "epochs": 1 })));
            }
            const plan = model.plan();
            console.log(`  training: first step ${seconds(first)}, then ${median(steps).toFixed(1)} ms a step (${(median(steps) / batch).toFixed(1)} ms a sample); ${plan.nodes.length} ops, planned peak ${megabytes(plan.peakMemory)}`);
            dataset.dispose();
        }
        const shape = [batch, ...sample.x.shape];
        const values = new (sample.x.dtype === "int32" ? Int32Array : Float32Array)(shape.reduce((a, b) => a * b, 1));
        const input = new gw.data.Tensor(values, shape, { "dtype": sample.x.dtype });
        const predict = async () => (await model.predict(input)).dispose();
        const firstPrediction = await timed(predict);
        const predictions = [];
        for (let run = 0; run < options.runs; run++) {
            predictions.push(await timed(predict));
        }
        input.dispose();
        console.log(`  predicting: first ${seconds(firstPrediction)}, then ${median(predictions).toFixed(1)} ms a batch (${(median(predictions) / batch).toFixed(1)} ms a sample)`);
        const held = gw.memory().bytes;
        console.log(`  held after: ${Object.entries(held).map(([id, bytes]) => `${id === resource ? "the resource" : id} ${megabytes(bytes)}`).join(", ")}`);
    } finally {
        await model.dispose();
    }
}

const options = parse(process.argv.slice(2));
for (const backend of options.backends) {
    const cpu = backend === "js" || backend === "wasm";
    if (!await gw.backend.isAvailable(backend)) {
        console.log(`"${backend}" is not available on this machine.`);
        continue;
    }
    const resource = await gw.backend.addResource({ backend, "options": cpu ? { "threads": options.threads } : {} });
    for (const name of options.networks) {
        console.log(`${name} on "${backend}"${cpu ? `, ${options.threads} threads` : ""}:`);
        try {
            await measure(name, resource, cpu, options);
        } catch (error) {
            console.log(`  failed: ${error.message.slice(0, 600)}`);
        }
    }
    await gw.backend.removeResource(resource);
}
