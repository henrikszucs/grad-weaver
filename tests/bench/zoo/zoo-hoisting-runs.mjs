// What zoo-hoisting.mjs runs in the processes it starts: the two models of a network (the kept
// work on and off) on one resource, timed in turns (--within), and one model's first prediction
// (--first).

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { NETWORKS } from "./networks.mjs";
import { predictionTime } from "./timing.mjs";

export const GPUS = new Set(["webgpu", "vulkan", "cuda"]);
export const SIDES = ["on", "off"];
// The backends whose dispatches are counted (through the device's `timing`).
const COUNTED = new Set(["vulkan", "cuda"]);
const LANGUAGE = new Set(["gpt2", "smollm-135m"]);

// What a model of `name` is created with: its resource, its precision, the hoisting on or off.
const createOptions = (name, resource, precision, side) => ({
    "resources": [resource], "compile": { ...(precision === "float32" ? {} : { precision }), "hoisting": side === "on" },
    ...(LANGUAGE.has(name) ? { "generation": true } : {})
});
const resourceOf = (backend, options) => gw.backend.addResource({ backend, "options": GPUS.has(backend) ? {} : { "threads": options.threads } });
export const errorOf = (error) => `${error.name}: ${String(error.message).split("\n")[0]}`;

// A dataset of `count` batches of `batch` made-up samples of `network` (as timing.mjs's), kept where
// they are used after their first pass (cacheMemory), so that a pass times its steps, not the
// samples made up on the host.
function datasetOf(network, batch, count) {
    const sample = network.sample(gw);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { batch, "cacheMemory": { "host": "2GB", "gpu": "4GB" } });
    dataset.add(...Array.from({ "length": count * batch }, (_, index) => index));
    return dataset;
}

// `network`'s inputs of a batch of `batch` made-up samples, on the host: a tensor of each input.
async function batchInputs(network, batch) {
    const samples = Array.from({ "length": batch }, (_, index) => network.sample(gw)(index));
    const inputs = [];
    for (let input = 0; input < [samples[0].x].flat().length; input++) {
        const parts = samples.map(({ x }) => [x].flat()[input]);
        const values = await Promise.all(parts.map((part) => part.data()));
        const joined = new values[0].constructor(values.reduce((size, each) => size + each.length, 0));
        values.reduce((at, each) => (joined.set(each, at), at + each.length), 0);
        inputs.push(new gw.data.Tensor(joined, [batch, ...parts[0].shape], { "dtype": parts[0].dtype }));
    }
    samples.forEach(({ x, y }) => [x, y].flat().forEach((tensor) => tensor.dispose()));
    return inputs;
}

// The ms of each of `work`'s `count` parts: the clock around `work()`, divided.
const perPart = async (work, count) => {
    const start = performance.now();
    await work();
    return (performance.now() - start) / count;
};

// The ms of a token of `model`'s generation: of 8 + `tokens` tokens less those of 8, by token.
async function tokenTime(model, network, tokens) {
    const prompt = Array.from({ "length": 16 }, (_, k) => (k * 977) % network.pytorch.vocabulary);
    const time = (length) => perPart(() => model.generate(prompt, { length, "temperature": 0 }), 1);
    const short = await time(8);
    return (await time(8 + tokens) - short) / tokens;
}

// The least of `runs` times of each side's timer, the sides in turns (the first of a run changing).
async function inTurns(timers, runs) {
    const times = { "on": [], "off": [] };
    for (let run = 0; run < runs; run++) {
        for (const side of run % 2 === 0 ? SIDES : [...SIDES].reverse()) {
            times[side].push(await timers[side]());
        }
    }
    return { "on": Math.min(...times.on), "off": Math.min(...times.off) };
}

// One kind's times of the two models: { on, off } in ms.
async function timeKind(kind, models, network, batches, resource, backend, options) {
    const dataset = kind === "evaluation" ? datasetOf(network, batches.predict, options.batches)
        : kind === "step" ? datasetOf(network, batches.train, options.batches) : null;
    const timers = {};
    for (const side of SIDES) {
        const model = models[side];
        timers[side] = {
            "prediction": () => predictionTime(model, network, batches.predict, resource, backend),
            "evaluation": () => perPart(() => model.evaluate(dataset), options.batches),
            "step": () => perPart(() => model.fit(dataset, { "epochs": 1 }), options.batches),
            "generation": () => tokenTime(model, network, options.tokens)
        }[kind];
    }
    try {
        // predictionTime() warms up on its own (3 s); the others run for half the warm-up each
        // first, once at least, which keeps the samples.
        if (kind !== "prediction") {
            for (const side of SIDES) {
                for (const start = performance.now(); performance.now() - start < options.warmUp * 500;) {
                    await timers[side]();
                }
            }
        }
        return await inTurns(timers, options.runs);
    } finally {
        dataset?.dispose();
    }
}

// The timed rows of every network on `backend` (in the process of --within), each told to `print` as it is timed.
export async function timedRows(options, backend, print) {
    if (!(await gw.backend.isAvailable(backend))) {
        return [{ backend, "error": "not available here" }];
    }
    const gpu = GPUS.has(backend);
    const resource = await resourceOf(backend, options);
    const rows = [];
    for (const name of options.names) {
        const network = NETWORKS[name];
        const kinds = options.kinds.filter((kind) => kind !== "first" && (kind !== "generation" || LANGUAGE.has(name)));
        for (const precision of options.precisions.filter((each) => kinds.length > 0 && (gpu || each === "float32"))) {
            const train = gpu ? network.batch : network.cpuBatch;
            const batches = { train, "predict": options.batch ?? train };
            const models = {};
            try {
                for (const side of SIDES) {
                    models[side] = await network.create(gw, createOptions(name, resource, precision, side));
                }
                for (const kind of kinds) {
                    const row = { "network": name, backend, precision, kind, "batch": { "step": batches.train, "generation": 1 }[kind] ?? batches.predict };
                    try {
                        Object.assign(row, await timeKind(kind, models, network, batches, resource, backend, options));
                    } catch (error) {
                        row.error = errorOf(error);
                    }
                    rows.push(row);
                    print(row);
                }
            } catch (error) {
                rows.push({ "network": name, backend, precision, "error": errorOf(error) });
                print(rows.at(-1));
            } finally {
                for (const model of Object.values(models)) {
                    await model.dispose();
                }
            }
        }
    }
    await gw.backend.removeResource(resource);
    return rows;
}

// A first prediction of one model in this process (that of --first): { first, built, memory, dispatches }.
export async function firstRun(options, name, backend, precision, side) {
    if (!(await gw.backend.isAvailable(backend))) {
        return { "error": "not available here" };
    }
    const network = NETWORKS[name];
    const resource = await resourceOf(backend, options);
    const inputs = await batchInputs(network, options.batch ?? (GPUS.has(backend) ? network.batch : network.cpuBatch));
    const start = performance.now();
    const model = await network.create(gw, createOptions(name, resource, precision, side));
    const built = performance.now() - start;
    const predict = async () => {
        const outputs = [await model.predict(inputs.length === 1 ? inputs[0] : inputs)].flat();
        await outputs[0].data();
        outputs.forEach((tensor) => tensor.dispose());
    };
    await predict();
    const run = { "first": performance.now() - start, built, "memory": gw.memory().bytes[resource] ?? 0, "dispatches": null };
    if (COUNTED.has(backend)) {
        await predict();
        const { device } = getResource(resource);
        let count = 0;
        device.timing = { "record": () => count++ };
        await predict();
        device.timing = null;
        run.dispatches = count;
    }
    return run;
}
