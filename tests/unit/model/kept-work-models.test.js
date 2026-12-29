// The work on weights alone that steps keep between their runs (core/runtime/executable/
// kept-work.js), in models on the CPU: with it and without it (compile.hoisting: false), the same
// numbers bit for bit, in bfloat16, where every pass casts the weights: a layer that does not train
// while the others do, phases, gradient accumulation, an optimizer's averages read between epochs,
// generation token by token, and predictions after setWeights(), importWeights() and of a model
// imported from its file.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { trainAccumulated } from "../../helpers/accumulated-models.js";
import { generationModel, predictedScores, STEPS, TOKENS } from "../../helpers/generation-models.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";
import { adam, adversaries, oneNetwork, samples, weightsOf } from "../../helpers/phased-models.js";

const BFLOAT16 = { "precision": "bfloat16" };

// Resolves `work(compile)` with the work kept and without: { numbers, kept }, the numbers it
// gives, the same bit for bit, and the units its training step keeps (model.plan()).
async function both(label, work) {
    const on = await work(BFLOAT16);
    const off = await work({ ...BFLOAT16, "hoisting": false });
    assertSameValues(on.numbers, off.numbers, label);
    assert.equal(off.kept ?? 0, 0, `${label}: nothing kept without hoisting`);
    return on;
}

// The losses of fit()'s logs, epoch after epoch.
const lossesOf = (logs) => logs.flatMap((epoch) => epoch.losses.train);

test("a layer that does not train keeps its weights' work in the training step, which trains as without it", async () => {
    const { kept } = await both("a frozen layer", async (compile) => {
        const input = new gw.layers.Input({ "name": "values", "shape": [8] });
        const frozen = new gw.layers.Dense({ "name": "frozen", "units": 6, "activation": "tanh", "trainable": false, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 1 }) }).connect(input);
        const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 2 }) }).connect(frozen);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }), compile });
        const logs = await model.fit(arrayDataset(waveSamples(32), { "batch": 8 }), { "epochs": 3 });
        const x = new gw.data.Tensor(waveSamples(3).flatMap((sample) => sample.x), [3, 8]);
        const y = await model.predict(x);
        const numbers = [...lossesOf(logs), ...Object.values(await weightsOf(model)).flat(), ...await y.data()];
        const { kept: units } = model.plan();
        [x, y].forEach((tensor) => tensor.dispose());
        await model.dispose();
        return { numbers, "kept": units.length };
    });
    assert.ok(kept > 0, "the frozen layer's casts are kept");
});

test("phases keep the work on the weights that the phase does not train, and train as without it", async () => {
    // The critic's phase reads the generator's weights, and the generator's the critic's.
    const { kept } = await both("phases", async (compile) => {
        const model = await gw.model.create({ ...adversaries(), compile });
        const data = samples({ "count": 12, "batch": 4 });
        const logs = await model.fit(data, { "epochs": 3 });
        const numbers = [...lossesOf(logs), ...Object.values(await weightsOf(model)).flat()];
        const { kept: units } = model.plan();
        data.dispose();
        await model.dispose();
        return { numbers, "kept": units.length };
    });
    assert.ok(kept > 0, "the generator's casts are kept in the critic's phase");
});

test("gradient accumulation keeps the weights' work between the updates, and trains as without it", async () => {
    await both("accumulation", async (compile) => {
        const { weights, history } = await trainAccumulated({ "steps": 4, compile });
        return { "numbers": [...lossesOf(history), ...Object.values(weights).flat()] };
    });
});

test("the averages of an optimizer and the weights, read in turn between epochs, give what they give without the work kept", async () => {
    await both("averages", async (compile) => {
        const model = await gw.model.create(oneNetwork("a", adam({ "ema": { "decay": 0.9 } }), { compile }));
        const data = samples({ "phased": false });
        const x = new gw.data.Tensor([1, 2, 3, -1, 0, 0.5], [2, 3]);
        const numbers = [];
        for (let epoch = 0; epoch < 3; epoch++) {
            numbers.push(...lossesOf(await model.fit(data, { "epochs": 1 })));
            for (const options of [{ "weights": "average" }, {}, { "weights": "average" }]) {
                const y = await model.predict(x, options);
                numbers.push(...await y.data());
                y.dispose();
            }
        }
        [x, data].forEach((each) => each.dispose());
        await model.dispose();
        return { numbers };
    });
});

test("generation token by token takes the weights' work kept, and gives what it gives without", async () => {
    await both("generation", async (compile) => {
        const model = await generationModel("attention", { compile });
        const numbers = (await predictedScores(model)).flat(2);
        const decoder = model.decoder();
        for (let position = 0; position < STEPS; position++) {
            const scores = await decoder.feed(TOKENS.map((tokens) => [tokens[position]]));
            numbers.push(...await scores.data());
            scores.dispose();
        }
        await decoder.dispose();
        await model.dispose();
        return { numbers };
    });
});

// A model of a Dense layer, a batch normalization and another Dense layer, its kernels from `seed`:
// one that trains, or with `compile` one that predicts alone, whose plan() is its prediction's.
function normalizedModel(seed, compile = null) {
    const input = new gw.layers.Input({ "name": "values", "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 12, "kernelInitializer": new gw.initializers.GlorotUniform({ seed }) }).connect(input);
    const normalized = new gw.layers.BatchNormalization({ "name": "norm" }).connect(hidden);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": seed + 1 }) }).connect(normalized);
    const training = compile === null ? { "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }) } : { compile };
    return gw.model.create({ "inputs": [input], "outputs": [output], ...training });
}

test("predictions after setWeights(), importWeights() and of a model imported from its file give what they give without the work kept", async () => {
    // Other weights, of two models trained an epoch (their batch normalizations' averages moved):
    // as tensors, and as a file.
    const trained = async (seed) => {
        const source = await normalizedModel(seed);
        await source.fit(arrayDataset(waveSamples(32), { "batch": 8 }), { "epochs": 1 });
        return source;
    };
    const first = await trained(3);
    const tensors = await first.getWeights({ "weights": "master" });
    const second = await trained(5);
    const file = await exportBytes(second);
    await Promise.all([first.dispose(), second.dispose()]);
    const { kept } = await both("writes", async (compile) => {
        const model = await normalizedModel(1, compile);
        const x = new gw.data.Tensor(waveSamples(3).flatMap((sample) => sample.x), [3, 8]);
        const numbers = [];
        const predicted = async (of) => {
            const y = await of.predict(x);
            numbers.push(...await y.data());
            y.dispose();
        };
        await predicted(model);
        await predicted(model);
        await model.setWeights(tensors);
        await predicted(model);
        await model.importWeights(file);
        await predicted(model);
        const imported = await gw.model.import(await exportBytes(model), { compile });
        await predicted(imported);
        await imported.setWeights(tensors);
        await predicted(imported);
        const { kept: units } = model.plan();
        x.dispose();
        await Promise.all([model.dispose(), imported.dispose()]);
        return { numbers, "kept": units.length };
    });
    assert.ok(kept > 0, "the prediction keeps the casts and the batch normalization's work");
    Object.values(tensors).forEach((tensor) => tensor.dispose());
});
