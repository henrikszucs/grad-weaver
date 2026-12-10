// Weights read from a model and set back (Model.getWeights(), setWeights()), for the tests on one
// resource, on several, in sections, on another instance and on a GPU: free of Node.

import gw from "../../src/index.js";
import { arrayDataset, waveSamples } from "./models.js";

const samples = waveSamples(24);
export const weightsDataset = () => arrayDataset(samples, { "batch": 8 });

/**
 * A model of 8 inputs and 2 outputs with every kind of weight: float32, the averages of a
 * BatchNormalization, and with `plan` a narrow float ("middle/kernel", fp8_e4m3) and a scaled
 * weight ("hidden/kernel", int8), each with a float32 master. `options` are model.create()'s.
 */
export async function weightsModel({ plan = true, ...options } = {}) {
    const initializer = (seed) => ({ "kernelInitializer": new gw.initializers.GlorotUniform({ seed }) });
    const input = new gw.layers.Input({ "name": "values", "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 6, ...initializer(1) }).connect(input);
    const normal = new gw.layers.BatchNormalization({ "name": "normal" }).connect(hidden);
    const middle = new gw.layers.Dense({ "name": "middle", "units": 5, "activation": "tanh", ...initializer(2) }).connect(normal);
    const dropped = new gw.layers.Dropout({ "name": "dropped", "rate": 0.2 }).connect(middle);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, ...initializer(3) }).connect(dropped);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }), ...options
    });
    if (!plan) {
        return model;
    }
    const planned = await gw.precision.apply(model, { "weights": { "hidden/kernel": "int8", "middle/kernel": "fp8_e4m3" }, "activations": {} });
    await model.dispose();
    return planned;
}

/** A model's predictions for the first samples, as numbers. */
export async function predictionsOf(model, options) {
    const input = new gw.data.Tensor(samples.slice(0, 5).flatMap(({ x }) => x), [5, 8]);
    const output = await model.predict(input, options);
    const values = Array.from(await output.data());
    [input, output].forEach((tensor) => tensor.dispose());
    return values;
}

/** The values of tensors by name, as arrays of numbers by name. */
export async function numbersOf(weights) {
    const entries = await Promise.all(Object.entries(weights).map(async ([name, tensor]) => [name, Array.from(await tensor.data())]));
    return Object.fromEntries(entries);
}

export const freeAll = (weights) => Object.values(weights).forEach((tensor) => tensor.dispose());

/**
 * Trains a model, keeps its weights, trains on and sets them back. Resolves to pairs [what, before,
 * after] that must be equal, number for number, and [what, before, between] in `moved`, which must
 * not. `options` are weightsModel()'s; `place` (a GPU resource) sets the weights from there.
 */
export async function weightsSetBack(options, place = null) {
    const model = await weightsModel(options);
    const results = async () => ({
        "declared": await predictionsOf(model),
        "master": await predictionsOf(model, { "weights": "master" }),
        "evaluation": Object.values(await model.evaluate(weightsDataset())).flat()
    });
    await model.fit(weightsDataset(), { "epochs": 2 });
    const before = await results();
    const kept = await model.getWeights({ "weights": "master" });
    const keptNumbers = await numbersOf(kept);
    await model.fit(weightsDataset(), { "epochs": 2 });
    const between = await results();
    const given = place === null ? kept : Object.fromEntries(await Promise.all(Object.entries(kept).map(async ([name, tensor]) => [name, await tensor.to(place)])));
    await model.setWeights(given, { "strict": true });
    const after = await results();
    const again = await model.getWeights({ "weights": "master" });
    const againNumbers = await numbersOf(again);
    [kept, given, again].forEach(freeAll);
    await model.dispose();
    return {
        "equal": [
            ...Object.keys(before).map((what) => [what, before[what], after[what]]),
            ...Object.keys(keptNumbers).map((name) => [name, keptNumbers[name], againNumbers[name]])
        ],
        "moved": Object.keys(before).map((what) => [what, before[what], between[what]])
    };
}
