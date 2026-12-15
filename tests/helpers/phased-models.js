// Models with phases for the tests of several categories: two networks that share nothing, each a
// phase; a generator and a critic; their samples; reading weights; and the checks that such a model
// (with `every`, metrics and sample weights), the running averages of a model's weights, and a
// BatchNormalization on two paths train on a GPU as on the CPU. Free of Node (the unit tests'
// assertions are in tests/unit/model/phase-models.js).

import gw from "../../src/index.js";
import { agree, check } from "../cases/webgpu/checks.js";
import { LEFT, RIGHT, TARGETS, twoPaths } from "./shared-norm-models.js";

const L = gw.layers;

// The mean squared difference of two inputs, per sample: an objective.
export class Difference extends L.Layer {
    call([a, b], ops) {
        return ops.reduceMean(ops.square(ops.sub(a, b)), [1]);
    }
}

export const sgd = (options = {}) => new gw.optimizers.SGD({ "learningRate": 0.1, ...options });
export const adam = (options = {}) => new gw.optimizers.Adam({ "learningRate": 0.01, ...options });

/** The layers of the network "a" (two Dense layers) or "b" (one) on the input `x`. */
export const networkOf = (name, x) => (name === "a"
    ? new L.Dense({ "units": 2, "name": "a" }).connect(new L.Dense({ "units": 4, "activation": "tanh", "name": "aHidden" }).connect(x))
    : new L.Dense({ "units": 2, "name": "b" }).connect(x));

/** create()'s options of two networks on one input, "a" and "b", each with an objective against the second input. */
export function twoNetworks(optimizers = [sgd(), adam()], more = {}) {
    const x = new L.Input({ "shape": [3] });
    const wanted = new L.Input({ "shape": [2] });
    const a = networkOf("a", x);
    const b = networkOf("b", x);
    return {
        "inputs": [x, wanted],
        "outputs": [a, b],
        "phases": [
            { "name": "first", "objectives": [new Difference().connect(a, wanted)], "trains": (name) => name.startsWith("a"), "optimizer": optimizers[0] },
            { "name": "second", "objectives": [new Difference().connect(b, wanted)], "trains": (name) => name.startsWith("b/"), "optimizer": optimizers[1] }
        ],
        ...more
    };
}

/** create()'s options of one of those networks as a model of its own, a loss in the objective's place. */
export function oneNetwork(name, optimizer, more = {}) {
    const x = new L.Input({ "shape": [3] });
    return { "inputs": [x], "outputs": [networkOf(name, x)], "losses": [new gw.losses.MeanSquaredError()], optimizer, ...more };
}

/**
 * create()'s options of a generator and a critic that share the critic's layer: the generator's
 * objective passes through it. `more({ made, ofReal, ofMade })` gives further options from the
 * generator's output and the critic's scores (outputs with metrics, say).
 */
export function adversaries(more = () => ({})) {
    const noise = new L.Input({ "shape": [3] });
    const real = new L.Input({ "shape": [2] });
    const made = new L.Dense({ "units": 2, "name": "generator" }).connect(new L.Dense({ "units": 4, "activation": "tanh", "name": "generatorHidden" }).connect(noise));
    const judge = new L.Dense({ "units": 1, "name": "critic" });
    const ofReal = judge.connect(real);
    const ofMade = judge.share({ "name": "criticOfMade" }).connect(made);
    class Fooling extends L.Layer {
        call([score], ops) {
            return ops.neg(ops.reduceMean(score, [1]));
        }
    }
    class Telling extends L.Layer {
        call([realScore, madeScore], ops) {
            return ops.reduceMean(ops.sub(madeScore, realScore), [1]);
        }
    }
    return {
        "inputs": [noise, real],
        "outputs": [made],
        "phases": [
            { "name": "critic", "objectives": [new Telling().connect(ofReal, ofMade)], "trains": (name) => name.startsWith("critic/"), "optimizer": new gw.optimizers.RMSprop({ "learningRate": 0.01 }) },
            { "name": "generator", "objectives": [new Fooling().connect(ofMade)], "trains": (name) => name.startsWith("generator"), "optimizer": sgd({ "learningRate": 0.05 }) }
        ],
        ...more({ made, ofReal, ofMade })
    };
}

/**
 * What a step of a built model with phases is fed its objectives' weights with, as
 * compareWithInterpreter() takes feeds: the weights it was built with.
 */
export const weightFeeds = (built) => Object.fromEntries(built.parts.lossWeights.map((weight, position) => [`objective:weight:${position}`, [[weight], [], "float64"]]));

export const xOf = (index) => [index / 4, 1, -index / 2];
export const wantedOf = (index) => [Math.sin(index), -1 + index / 5];

/**
 * `count` samples in batches of `batch`: for a model with phases two inputs and no targets (with
 * `targets(index)`, those as "y"), or with `phased` false an input and a target, for a network
 * alone; with `weight(index)`, each sample's weight; with `batches`, only those batches of them
 * (numbers from 0), in that order.
 */
export function samples({ count = 12, batch = 4, phased = true, targets = null, weight = null, batches = null } = {}) {
    const tensor = (values) => new gw.data.Tensor(values, [values.length]);
    const weighed = (index) => (weight ? { "weight": weight(index) } : {});
    const dataset = new gw.data.Dataset(async (index) => (phased
        ? { "x": [tensor(xOf(index)), tensor(wantedOf(index))], ...(targets ? { "y": targets(index).map(tensor) } : {}), ...weighed(index) }
        : { "x": tensor(xOf(index)), "y": tensor(wantedOf(index)), ...weighed(index) }), { batch });
    const all = Array.from({ "length": count }, (_, index) => index);
    dataset.add(...(batches === null ? all : batches.flatMap((number) => all.slice(number * batch, (number + 1) * batch))));
    return dataset;
}

/** A model's weights as arrays by name, of those whose names start with `prefix`. */
export async function weightsOf(model, prefix = "", options = {}) {
    const tensors = await model.getWeights(options);
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        if (name.startsWith(prefix)) {
            values[name] = Array.from(await tensor.data());
        }
        tensor.dispose();
    }
    return values;
}

/** Adds `count` resources of `backend`; resolves to their ids. */
export async function resourcesOf(count, backend = "js") {
    const ids = [];
    for (let index = 0; index < count; index++) {
        ids.push(await gw.backend.addResource({ backend }));
    }
    return ids;
}

// Checks that two results of weights by name agree within `tolerance`.
function weightsAgree(actual, expected, tolerance, label) {
    check(Object.keys(actual).join() === Object.keys(expected).join(), `${label}: the weights ${Object.keys(actual)}, not ${Object.keys(expected)}`);
    for (const name of Object.keys(expected)) {
        agree(actual[name], expected[name], "float32", tolerance, `${label}: ${name}`);
    }
}

// The fit() logs of a model with phases as numbers: each epoch's losses and metrics, in order.
const logNumbers = (logs) => logs.flatMap((epoch) => [...epoch.losses.train, ...Object.values(epoch.metrics?.train ?? {}).flat()]);

/**
 * Checks that a generator and a critic train on a GPU resource as on the CPU (`cpu`), within
 * float32 precision: the critic on every batch and the generator on every second (`every`), each
 * sample weighed (`sampleWeights`), with metrics of the critic's scores; their weights, fit()'s
 * losses and metrics, and evaluate()'s.
 */
export async function phasesAgree(cpu, gpu) {
    const { tensors } = gw.memory();
    const weight = (index) => [0, 1, 2.5, 0.25][index % 4] + (index === 5 ? 3 : 0);
    const results = [];
    for (const resource of [cpu, gpu]) {
        const options = adversaries(({ made, ofReal, ofMade }) => ({
            "outputs": [made, ofReal, ofMade],
            "metrics": [new gw.metrics.MeanAbsoluteError({ "output": 1, "name": "ofReal" }), new gw.metrics.MeanAbsoluteError({ "output": 2, "name": "ofMade" })],
            "sampleWeights": true,
            "resources": [resource]
        }));
        options.phases[1].every = 2;
        const model = await gw.model.create(options);
        const data = samples({ "count": 14, "batch": 4, "targets": () => [[1], [0]], weight });
        try {
            const logs = await model.fit(data, { "epochs": 3 });
            results.push({ "weights": await weightsOf(model), "logs": logNumbers(logs), "evaluated": (await model.evaluate(data)).losses });
        } finally {
            data.dispose();
            await model.dispose();
        }
    }
    const [onCpu, onGpu] = results;
    weightsAgree(onGpu.weights, onCpu.weights, 1e-4, "the weights");
    agree(onGpu.logs, onCpu.logs, "float32", 1e-4, "the losses and metrics of fit()");
    agree(onGpu.evaluated, onCpu.evaluated, "float32", 1e-4, "evaluate()");
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}

/**
 * Checks that the running averages of a model's weights (Adam's `ema`) are kept on a GPU resource
 * as on the CPU (`cpu`), within float32 precision: read by getWeights(), predict() and
 * evaluate(), each with `weights: "average"`.
 */
export async function averagesAgree(cpu, gpu) {
    const { tensors } = gw.memory();
    const results = [];
    for (const resource of [cpu, gpu]) {
        const model = await gw.model.create(oneNetwork("a", adam({ "ema": { "decay": 0.9 } }), { "metrics": [new gw.metrics.MeanAbsoluteError()], "resources": [resource] }));
        const data = samples({ "phased": false });
        const x = new gw.data.Tensor([1, 2, 3, -1, 0, 0.5], [2, 3]);
        try {
            await model.fit(data, { "epochs": 2 });
            const y = await model.predict(x, { "weights": "average" });
            const predicted = Array.from(await y.data());
            y.dispose();
            const evaluated = await model.evaluate(data, { "weights": "average" });
            results.push({ "averages": await weightsOf(model, "", { "weights": "average" }), "weights": await weightsOf(model), predicted, "evaluated": [...evaluated.losses, ...Object.values(evaluated.metrics).flat()] });
        } finally {
            x.dispose();
            data.dispose();
            await model.dispose();
        }
    }
    const [onCpu, onGpu] = results;
    weightsAgree(onGpu.averages, onCpu.averages, 1e-4, "the averages");
    weightsAgree(onGpu.weights, onCpu.weights, 1e-4, "the weights");
    agree(onGpu.predicted, onCpu.predicted, "float32", 1e-4, "predict() of the averages");
    agree(onGpu.evaluated, onCpu.evaluated, "float32", 1e-4, "evaluate() of the averages");
    check(onCpu.averages["a/kernel"].some((value, index) => value !== onCpu.weights["a/kernel"][index]), "the averages differ from the weights");
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}

/**
 * Checks that a BatchNormalization on two paths (twoPaths(): one layer and its share()) trains on
 * a GPU resource as on the CPU (`cpu`), within float32 precision: its running averages updated once
 * per path, in order, and gamma and beta, after three steps.
 */
export async function sharedNormAgrees(cpu, gpu) {
    const { tensors } = gw.memory();
    const results = [];
    for (const resource of [cpu, gpu]) {
        const model = await gw.model.create({ ...twoPaths(), "resources": [resource] });
        const data = new gw.data.Dataset(async (index) => ({
            "x": [new gw.data.Tensor(LEFT.slice(2 * index, 2 * index + 2), [2]), new gw.data.Tensor(RIGHT.slice(2 * index, 2 * index + 2), [2])],
            "y": new gw.data.Tensor(TARGETS.slice(2 * index, 2 * index + 2), [2])
        }), { "batch": 4 });
        data.add(0, 1, 2, 3);
        try {
            await model.fit(data, { "epochs": 3 });
            results.push(await weightsOf(model));
        } finally {
            data.dispose();
            await model.dispose();
        }
    }
    weightsAgree(results[1], results[0], 1e-4, "the normalization's weights and averages");
    check(results[0]["norm/movingMean"].some((value) => value !== 0), "the averages moved");
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}
