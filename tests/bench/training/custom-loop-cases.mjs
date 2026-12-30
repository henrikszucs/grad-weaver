// GradWeaver on one backend, in a process of its own, for custom-loop.mjs: a training step of the
// benchmarks' networks (workloads.mjs: mnist-cnn, cifar10-cnn, shakespeare) and of ResNet-18 (the
// zoo's port of torchvision's, on CIFAR's 32 x 32 images) by fit() and by a loop of one's own, a
// Computation that writes fit()'s step out (ops.predict() of the training pass, ops.loss(),
// ops.gradients() of ops.weights(), ops.update(); docs/plans/done/2026-12-30-training-loops-over-models.md),
// on random samples of their shapes. Each way has a model of its own. After a warm-up (each way
// once, as it compiles; on a GPU both in turns for 8 s, so that the GPU is at its clocks), rounds
// of `steps` steps of each way, in turns, the first way of a round the other one of the round
// before: fit() over a dataset of them, and the loop's runs one after the other, the last one's
// loss read. Each way's time is its least round's. Prints a line of JSON per network and way.
//
//   node tests/bench/training/custom-loop-cases.mjs <backend> [--quick] [--threads n]
//        [--networks mnist-cnn,cifar10-cnn,shakespeare,resnet18] [--precision float32|bfloat16]
//
// It uses the sources (src/).

import gw from "../../../src/index.js";
import { resnet } from "../../zoo/models/resnet.js";
import { modelOf } from "../shared/gradweaver.mjs";
import { BENCHMARKS, randomNumbers } from "../shared/workloads.mjs";

const [backend, ...flags] = process.argv.slice(2);
const flag = (name, otherwise) => (flags.includes(name) ? flags[flags.indexOf(name) + 1] : otherwise);
const quick = flags.includes("--quick");
const threads = Number(flag("--threads", "8"));
const networks = flag("--networks", "mnist-cnn,cifar10-cnn,shakespeare,resnet18").split(",");
const precision = flag("--precision", "float32");
const [warmup, steps, rounds, warmUp] = quick ? [2, 5, 1, 1000] : [4, 20, 3, 8000];
const emit = (line) => console.log(JSON.stringify({ "framework": "GradWeaver", backend, precision, ...line }));

// Each network: its samples' description (as samplesOf() gives one: the shape of a sample, its
// scores, the kind of its targets), its batch, and how its model is made.
const NETWORKS = {
    "mnist-cnn": { "samples": { "shape": [28, 28, 1], "outputs": 10, "kind": "classes" }, "batch": BENCHMARKS["mnist-cnn"].batch },
    "cifar10-cnn": { "samples": { "shape": [32, 32, 3], "outputs": 10, "kind": "classes" }, "batch": BENCHMARKS["cifar10-cnn"].batch },
    "shakespeare": { "samples": { "shape": [BENCHMARKS.shakespeare.transformer.context], "outputs": 65, "kind": "tokens" }, "batch": BENCHMARKS.shakespeare.batch },
    "resnet18": { "samples": { "shape": [32, 32, 3], "outputs": 10, "kind": "labels" }, "batch": 32 }
};

if (!(await gw.backend.isAvailable(backend))) {
    emit({ "error": "not available here" });
    process.exit(0);
}
const cpu = backend === "js" || backend === "wasm";
const resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { threads } } : {}) });
const round = (value) => Math.round(value * 100) / 100;
const compile = precision === "float32" ? undefined : { precision };

// The model of a network on the resource.
function made(name) {
    const { samples } = NETWORKS[name];
    if (name !== "resnet18") {
        return modelOf(gw, BENCHMARKS[name], samples, resource, compile);
    }
    const { input, output } = resnet(gw, { "classes": samples.outputs, "size": [32, 32] });
    return gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource], ...(compile ? { compile } : {}),
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01, "momentum": 0.9, "form": "pytorch" })
    });
}

// `count` batches of random samples of a network: [{ x, y }] of typed arrays, a batch each.
function batchesOf(name, count) {
    const { samples, batch } = NETWORKS[name];
    const random = randomNumbers(count * batch);
    const size = samples.shape.reduce((product, length) => product * length, 1);
    return Array.from({ "length": count }, () => {
        if (samples.kind === "tokens") {
            const tokens = () => Int32Array.from({ "length": batch * size }, () => Math.floor(random() * samples.outputs));
            return { "x": tokens(), "y": tokens() };
        }
        const x = Float32Array.from({ "length": batch * size }, () => random());
        const labels = Array.from({ "length": batch }, () => Math.floor(random() * samples.outputs));
        const y = samples.kind === "labels" ? Int32Array.from(labels) : Float32Array.from({ "length": batch * samples.outputs }, (_, k) => (labels[Math.floor(k / samples.outputs)] === k % samples.outputs ? 1 : 0));
        return { x, y };
    });
}

// The shapes of a network's batch of inputs and of targets, and the targets' shape of one sample.
function shapesOf(name) {
    const { samples, batch } = NETWORKS[name];
    const target = samples.kind === "tokens" ? samples.shape : samples.kind === "labels" ? [] : [samples.outputs];
    return { "x": [batch, ...samples.shape], "y": [batch, ...target], target };
}

// A dataset of `batches` for fit(), in their order.
function datasetOf(name, batches) {
    const { samples, batch } = NETWORKS[name];
    const { target } = shapesOf(name);
    const [inputSize, targetSize] = [samples.shape, target].map((shape) => shape.reduce((product, length) => product * length, 1));
    const dtypeOf = (values) => ({ "dtype": values instanceof Int32Array ? "int32" : "float32" });
    const dataset = new gw.data.Dataset(async (index) => {
        const { x, y } = batches[Math.floor(index / batch)];
        const k = index % batch;
        return {
            "x": new gw.data.Tensor(x.slice(k * inputSize, (k + 1) * inputSize), samples.shape, dtypeOf(x)),
            "y": new gw.data.Tensor(y.slice(k * targetSize, (k + 1) * targetSize), target, dtypeOf(y))
        };
    }, { batch });
    dataset.add(...Array.from({ "length": batches.length * batch }, (_, index) => index));
    return dataset;
}

// fit() on a model of its own: a function that trains it over a set of batches ("warm" or
// "timed"), and its disposal.
async function byFit(name, sets) {
    const model = await made(name);
    const datasets = Object.fromEntries(Object.entries(sets).map(([which, batches]) => [which, datasetOf(name, batches)]));
    return {
        "train": async (which) => {
            await model.fit(datasets[which], { "epochs": 1 });
        },
        "dispose": () => model.dispose()
    };
}

// A loop on a model of its own, as byFit(): its runs one after the other over a set of batches
// (host tensors, moved by each run), the last run's loss read.
async function byLoop(name, sets) {
    const model = await made(name);
    const shapes = shapesOf(name);
    const tensorsOf = ({ x, y }) => [
        new gw.data.Tensor(x, shapes.x, { "dtype": x instanceof Int32Array ? "int32" : "float32" }),
        new gw.data.Tensor(y, shapes.y, { "dtype": y instanceof Int32Array ? "int32" : "float32" })
    ];
    const loop = new gw.ops.Computation({
        "models": [model],
        "call": (ops, x, y) => {
            const loss = ops.loss(model, ops.predict(model, x, { "training": true }), y);
            ops.update(model, ops.gradients(loss, ops.weights(model)));
            return loss;
        }
    });
    const tensors = Object.fromEntries(Object.entries(sets).map(([which, batches]) => [which, batches.map(tensorsOf)]));
    return {
        "train": async (which) => {
            for (const [index, given] of tensors[which].entries()) {
                const loss = await loop.run(given);
                if (index === tensors[which].length - 1) {
                    await loss.data();
                }
                loss.dispose();
            }
        },
        "dispose": async () => {
            Object.values(tensors).flat(2).forEach((tensor) => tensor.dispose());
            loop.dispose();
            await model.dispose();
        }
    };
}

// The milliseconds of a step of each way: the warm-up, then rounds in turns, the least of each.
async function timesOf(name) {
    const batches = batchesOf(name, warmup + steps);
    const sets = { "warm": batches.slice(0, warmup), "timed": batches.slice(warmup) };
    const ways = { "fit()": await byFit(name, sets), "a loop": await byLoop(name, sets) };
    try {
        for (const started = performance.now(); ;) {
            for (const way of Object.values(ways)) {
                await way.train("warm");
            }
            if (cpu || performance.now() - started >= warmUp) {
                break;
            }
        }
        const times = { "fit()": [], "a loop": [] };
        for (let turn = 0; turn < rounds; turn++) {
            for (const way of turn % 2 === 0 ? ["fit()", "a loop"] : ["a loop", "fit()"]) {
                const started = performance.now();
                await ways[way].train("timed");
                times[way].push((performance.now() - started) / steps);
            }
        }
        return Object.entries(times).map(([way, each]) => ({ way, "ms": round(Math.min(...each)) }));
    } finally {
        for (const way of Object.values(ways)) {
            await way.dispose();
        }
    }
}

try {
    for (const name of networks) {
        if (!NETWORKS[name]) {
            emit({ "network": name, "error": `no network "${name}"` });
            continue;
        }
        for (const { way, ms } of await timesOf(name)) {
            emit({ "network": name, "batch": NETWORKS[name].batch, way, ms });
        }
    }
} catch (error) {
    emit({ "error": error.message });
} finally {
    await gw.backend.removeResource(resource);
}
