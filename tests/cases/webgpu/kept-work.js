// GPU cases: the work of a step on its weights alone, kept between its runs on the device
// (src/core/runtime/executable/kept-work.js, docs/plans/done/2026-12-29-work-on-weights-kept.md): a
// prediction in float32 and in bfloat16 as it gives it without (compile.hoisting: false), worked out
// again after each kind of write and only then (setHost(), place(), a training step's assignments on
// the device), steps that share what they keep, a run with another store, a step started behind
// one that assigns a weight after its turn, and models of the public API whose values are counted
// and freed. They run on the backend of the devices they are given (`devices.backend`, default
// gpuBackend's: "webgpu", or "vulkan" and "cuda", which run them too), so that the WebGL cases can
// run them too.

import gw from "../../../src/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { onRetired } from "../../../src/core/runtime/variables/stamps.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel, LEARNING_RATE } from "../../../src/model/build/index.js";
import { withPrecision } from "../../../src/precision/uniform.js";
import { arrayDataset } from "../../helpers/models.js";
import { agree, caseList, check, gpuBackend, newGraph, same } from "./checks.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? gpuBackend.name;
// How far a prediction may be from another of the same model: the GPU's float32, and a step of
// bfloat16 where one adds up in another order.
const TOLERANCE = { "float32": 1e-5, "bfloat16": 1e-2 };

// A model of a Dense layer, a batch normalization and another Dense layer, in `precision`. The first
// layer has no bias: before a batch normalization, which takes the batch's mean away, its gradient
// is rounding alone, which Adam's first step makes a step of the whole learning rate, its sign the
// device's (a prediction after a training step 0.5% from the interpreter's).
function normalized(precision) {
    const input = new gw.layers.Input({ "shape": [6] });
    let x = new gw.layers.Dense({ "units": 40, "useBias": false, "name": "first" }).connect(input);
    x = new gw.layers.BatchNormalization({ "name": "norm" }).connect(x);
    x = new gw.layers.Dense({ "units": 24, "name": "last" }).connect(x);
    return withPrecision(buildModel({ "inputs": [input], "outputs": [x], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), precision, { "parallel": false });
}

const random = new Random(5, "kept-work");
const numbers = (count) => Array.from({ "length": count }, () => random.normal());
const featuresOf = (built) => ({ [built.inputNames[0]]: new Tensor(numbers(24), [4, 6]) });

// Runs `work()`: what it resolves to, and how many values' stamps were retired meanwhile, which a
// kept part's writes retire.
async function counted(work) {
    let count = 0;
    const stop = onRetired(() => count++);
    try {
        return { "result": await work(), count };
    } finally {
        stop();
    }
}

// A step's results as arrays, its tensors freed.
async function valuesOf(executable, options) {
    const results = await executable.run(options);
    const values = results.map((tensor) => Array.from(tensor[VALUES]));
    results.forEach((tensor) => tensor.dispose());
    return values;
}

add("a prediction keeps its work on the weights on the device, gives what it gives without it, and does it again after each kind of write alone", async (devices) => {
    const options = { "backend": backendOf(devices), "device": devices.device, "resource": "kept-work" };
    for (const precision of ["float32", "bfloat16"]) {
        const built = normalized(precision);
        const store = new DeviceVariableStore(built.graph, devices.device);
        const reference = new VariableStore(built.graph);
        const predict = new Executable(built.graph, built.predict, options);
        const without = new Executable(built.graph, built.predict, { ...options, "hoisting": false });
        const train = new Executable(built.graph, built.train, options);
        try {
            check(predict.plan(4).kept.length > 0, `${precision}: work kept`);
            const predicted = async (label, wanted) => {
                const feeds = featuresOf(built);
                const { result, count } = await counted(() => valuesOf(predict, { feeds, "variables": store }));
                check(wanted ? count > 0 : count === 0, `${precision}, ${label}: the kept work ${wanted ? "is done" : "is not done again"} (${count} values written)`);
                const [expected] = await valuesOf(without, { feeds, "variables": store });
                agree(result[0], expected, "float32", TOLERANCE[precision], `${precision}, ${label}: as without the work kept`);
                if (precision === "float32") {
                    const [interpreted] = run(built.graph, { feeds, "fetches": built.predict.fetches, "variables": reference, "assign": [] });
                    agree(result[0], interpreted[VALUES], "float32", 1e-4, `${label}: as the interpreter`);
                    interpreted.dispose();
                }
                Object.values(feeds).forEach((tensor) => tensor.dispose());
            };
            await predicted("the first run", true);
            await predicted("the next", false);
            const variance = Float32Array.from(numbers(40), Math.abs);
            for (const write of ["setHost", "place"]) {
                store[write]("norm/movingVariance", variance.slice());
                reference.set("norm/movingVariance", variance.slice());
                await predicted(`after ${write}()`, true);
            }
            const feeds = { ...featuresOf(built), [built.targetNames[0]]: new Tensor(numbers(96), [4, 24]), [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }) };
            (await train.run({ feeds, "variables": store })).forEach((tensor) => tensor.dispose());
            run(built.graph, { feeds, "fetches": [], "variables": reference, "assign": built.train.assigns }).forEach((tensor) => tensor.dispose());
            Object.values(feeds).forEach((tensor) => tensor.dispose());
            await predicted("after a training step", true);
            await predicted("after it once", false);
        } finally {
            [predict, without, train, store].forEach((each) => each.dispose());
        }
    }
});

add("steps share what they keep on the device, and a run with another store works it out from that store", async (devices) => {
    const options = { "backend": backendOf(devices), "device": devices.device, "resource": "kept-work" };
    const built = normalized("bfloat16");
    const stores = [new DeviceVariableStore(built.graph, devices.device), new DeviceVariableStore(built.graph, devices.device)];
    stores[1].setHost("last/kernel", Float32Array.from(numbers(40 * 24)));
    const predict = new Executable(built.graph, built.predict, options);
    const evaluate = new Executable(built.graph, built.evaluate, options);
    const without = new Executable(built.graph, built.predict, { ...options, "hoisting": false });
    const feeds = featuresOf(built);
    const targets = { ...feeds, [built.targetNames[0]]: new Tensor(numbers(96), [4, 24]) };
    try {
        await valuesOf(predict, { feeds, "variables": stores[0] });
        const { count } = await counted(() => valuesOf(evaluate, { "feeds": targets, "variables": stores[0] }));
        check(count === 0, `the evaluation takes the prediction's values (${count} written)`);
        for (const [label, at] of [["the other store", 1], ["the first again", 0], ["the other again", 1]]) {
            const { result, "count": written } = await counted(() => valuesOf(predict, { feeds, "variables": stores[at] }));
            check(written > 0, `${label}: worked out from its store`);
            agree(result[0], (await valuesOf(without, { feeds, "variables": stores[at] }))[0], "float32", TOLERANCE.bfloat16, `${label}: as without the work kept`);
        }
    } finally {
        [predict, evaluate, without, ...stores].forEach((each) => each.dispose());
        [targets[built.targetNames[0]], ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
});

// A step whose turn ends at its submit gives a variable on the host its new value afterwards, in
// its tail (a float64 sum, from what it reads back). A prediction started behind it whose kept
// work reads that variable waits for the tail before it compares stamps.
add("a step started behind one that assigns a weight after its turn works out what it keeps from the new value", async (devices) => {
    const { graph, ops } = newGraph();
    const sum = graph.addVariable("sum", [], { "dtype": "float64", "initialValue": [0] });
    const x = ops.input("x", [BATCH, 64]);
    ops.assign(sum, ops.add(ops.read(sum), ops.cast(ops.reduceSum(ops.mul(x, 2)), "float64")));
    const assigns = [graph.nodes.at(-1)];
    const options = { "backend": backendOf(devices), "device": devices.device, "resource": "kept-work" };
    const adding = new Executable(graph, { "fetches": [], assigns }, options);
    // The square root of the sum plus one, kept: the step's work on its variable alone.
    const reading = new Executable(graph, { "fetches": [ops.mul(x, ops.cast(ops.sqrt(ops.add(ops.read(sum), 1)), "float32"))] }, options);
    const variables = new DeviceVariableStore(graph, devices.device);
    const feeds = { "x": new Tensor(new Float32Array(128).fill(1), [2, 64]) };
    try {
        check(reading.plan(2).kept.length > 0, "the square root is kept");
        const steps = [adding.run({ feeds, variables }), reading.run({ feeds, variables }), adding.run({ feeds, variables }), adding.run({ feeds, variables }), reading.run({ feeds, variables })];
        const results = await Promise.all(steps);
        same(Array.from(results[1][0][VALUES]).slice(0, 2), [Math.fround(Math.sqrt(257)), Math.fround(Math.sqrt(257))], "after one sum of 256");
        same(Array.from(results[4][0][VALUES]).slice(0, 2), [Math.fround(Math.sqrt(769)), Math.fround(Math.sqrt(769))], "after three");
        results.flat().forEach((tensor) => tensor.dispose());
    } finally {
        [adding, reading, variables, feeds.x].forEach((each) => each.dispose());
    }
});

// A model of the public API with the work kept and without, in bfloat16: its predictions, before
// and after training and setWeights(), and the memory of its resource.
add("a model in bfloat16 predicts as without its work kept, counts the values it keeps, and frees them", async (devices) => {
    const backend = backendOf(devices);
    const resource = await gw.backend.addResource({ backend, "options": devices.options ?? {} });
    const make = (compile) => {
        const input = new gw.layers.Input({ "shape": [6] });
        const hidden = new gw.layers.BatchNormalization({ "name": "norm" }).connect(new gw.layers.Dense({ "units": 40, "name": "first" }).connect(input));
        const output = new gw.layers.Dense({ "units": 3, "name": "last" }).connect(hidden);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [resource], "compile": { "precision": "bfloat16", ...compile } });
    };
    const x = new gw.data.Tensor(numbers(48), [8, 6]);
    const models = [];
    try {
        models.push(await make({}), await make({ "hoisting": false }));
        const predicted = async (label) => {
            const [on, off] = await Promise.all(models.map(async (model) => {
                const y = await model.predict(x);
                const values = Array.from(await y.data());
                y.dispose();
                return values;
            }));
            agree(on, off, "float32", TOLERANCE.bfloat16, label);
        };
        await predicted("the first prediction");
        const kept = gw.memory().bytes[resource];
        await predicted("the next");
        check(gw.memory().bytes[resource] === kept, "the next prediction keeps nothing more");
        const samples = Array.from({ "length": 16 }, () => ({ "x": numbers(6), "y": numbers(3) }));
        for (const model of models) {
            await model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 2 });
        }
        await predicted("after training");
        const weights = await models[1].getWeights();
        await models[0].setWeights(weights);
        Object.values(weights).forEach((tensor) => tensor.dispose());
        await predicted("after setWeights()");
    } finally {
        x.dispose();
        for (const model of models) {
            await model.dispose();
        }
        check((gw.memory().bytes[resource] ?? 0) === 0, `the resource holds ${gw.memory().bytes[resource]} bytes after the models are disposed`);
        await gw.backend.removeResource(resource).catch(() => {});
    }
}, { "ownResource": true });
