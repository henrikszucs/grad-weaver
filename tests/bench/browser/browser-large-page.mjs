// The page of browser-large.mjs: one network of large-networks.mjs on one backend of this browser,
// from the sources (src/), as large.mjs measures it in Node: how long it takes to build, its first
// training step and first prediction (they compile), a later step and prediction (the median), and
// the memory the plan says a step needs and the resource holds after. Where a stage fails, what
// failed and the error's name and message are the result, since finding those is what this is for.
// It sets window.environment, window.largeNetworks and window.measureLarge(name, backend,
// { batch, runs, predict, threads }).

import gw from "../../../src/index.js";
import { rendererName } from "./browser-samples.mjs";
import { NETWORKS } from "../large/large-networks.mjs";

async function timed(run) {
    const start = performance.now();
    await run();
    return performance.now() - start;
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];

// What the measurement found so far, and what it was doing when an error ended it.
async function measure(name, resource, cpu, { batch: given, runs, predict }, result) {
    const network = NETWORKS[name];
    const batch = given ?? (cpu ? network.cpuBatch : network.batch);
    result.batch = batch;
    let model = null;
    result.stage = "build";
    result.build = await timed(async () => {
        model = await network.create(resource);
    });
    const summary = model.summary();
    result.parameters = summary.parameters;
    result.layers = summary.layers.length;
    try {
        const sample = network.sample();
        if (!predict) {
            const dataset = new gw.data.Dataset(async () => network.sample(), { batch });
            dataset.add(...Array.from({ "length": batch }, (_, index) => index));
            result.stage = "first training step";
            result.firstStep = await timed(() => model.fit(dataset, { "epochs": 1 }));
            const plan = model.plan();
            result.ops = plan.nodes.length;
            result.peak = plan.peakMemory;
            result.stage = "training steps";
            const steps = [];
            for (let run = 0; run < runs; run++) {
                steps.push(await timed(() => model.fit(dataset, { "epochs": 1 })));
            }
            result.step = median(steps);
            dataset.dispose();
        }
        const shape = [batch, ...sample.x.shape];
        const values = new (sample.x.dtype === "int32" ? Int32Array : Float32Array)(shape.reduce((a, b) => a * b, 1));
        const input = new gw.data.Tensor(values, shape, { "dtype": sample.x.dtype });
        const once = async () => {
            const scores = await model.predict(input);
            await scores.data();
            scores.dispose();
        };
        result.stage = "first prediction";
        result.firstPrediction = await timed(once);
        result.stage = "predictions";
        const predictions = [];
        for (let run = 0; run < runs; run++) {
            predictions.push(await timed(once));
        }
        result.prediction = median(predictions);
        input.dispose();
        result.held = gw.memory().bytes[resource] ?? 0;
        result.stage = null;
    } finally {
        await model.dispose();
    }
}

window.largeNetworks = Object.keys(NETWORKS);

window.measureLarge = async (name, backend, settings) => {
    if (!(await gw.backend.isAvailable(backend))) {
        return { "skipped": "not available in this browser" };
    }
    const cpu = backend === "wasm" || backend === "js";
    const result = { "stage": "adding the resource" };
    let resource = null;
    try {
        resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { "threads": settings.threads } } : {}) });
        await measure(name, resource, cpu, settings, result);
    } catch (error) {
        result.failed = { "stage": result.stage, "name": error.name, "message": String(error.message).slice(0, 1200) };
    } finally {
        if (resource !== null) {
            await gw.backend.removeResource(resource).catch(() => {});
        }
    }
    return result;
};

window.environment = { "library": gw.version, "browser": navigator.userAgent, "renderer": rendererName(), "cores": navigator.hardwareConcurrency };
