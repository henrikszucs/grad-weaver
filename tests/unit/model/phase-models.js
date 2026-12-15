// Models with phases for the tests of this folder (phases-*.test.js, averages-resources.test.js):
// two networks that share nothing, each a phase; a generator and a critic; their samples; and
// reading and comparing weights.

import assert from "node:assert/strict";
import gw from "../../../src/index.js";
import { assertSameValues } from "../../helpers/helpers.js";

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

export function assertSameWeights(actual, expected, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const name of Object.keys(expected)) {
        assertSameValues(actual[name], expected[name], `${label}: ${name}`);
    }
}

/** Fails unless every weight of `actual` is within `tolerance`, relative to 1 at least, of `expected`'s. */
export function assertWeightsClose(actual, expected, tolerance, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const [name, values] of Object.entries(expected)) {
        values.forEach((value, index) => assert.ok(Math.abs(actual[name][index] - value) <= tolerance * Math.max(1, Math.abs(value)), `${label}: ${name}[${index}] is ${actual[name][index]}, not ${value}`));
    }
}

/** Adds `count` resources of `backend`; resolves to their ids. */
export async function resourcesOf(count, backend = "js") {
    const ids = [];
    for (let index = 0; index < count; index++) {
        ids.push(await gw.backend.addResource({ backend }));
    }
    return ids;
}
