// An LSTM's and a GRU's whole sequence as one op (lstm, gru: src/ops/definitions/composite/
// recurrent.js): its predictions on the CPU are bit for bit those of the layer unrolled (an
// activation of one's own keeps a layer unrolled, as before), forwards and backwards, masked, of
// every step and with the states, in Bidirectional, of other activations and under precision
// plans; a sequence of float64 into weights of float32 is unrolled as before, calculating in
// float64; a model saved unrolled, as every model before the op, loads and predicts the same; and
// training follows the layer unrolled within float32's roundings, and under a bfloat16 plan within
// bfloat16's, its recurrent kernel's gradient summed by one product.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose, assertSameValues } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { Given, numbers, referenceRecurrent } from "../../helpers/recurrent-reference.js";

const { LSTM, GRU, Input, Bidirectional, Dense } = gw.layers;
const [BATCH, STEPS, FEATURES, UNITS] = [3, 5, 2, 4];
const X = numbers(BATCH * STEPS * FEATURES, 7, 1);
// Padding at the end, at the start and inside.
const MASK = [1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0];
// The activations as functions of one's own: the layer is unrolled; and others by name, with theirs.
const OWN = { "activation": (x, ops) => ops.tanh(x), "recurrentActivation": (x, ops) => ops.sigmoid(x) };
const NAMED = { "activation": "softsign", "recurrentActivation": "hardSigmoid" };
const NAMED_OWN = { "activation": (x, ops) => ops.softsign(x), "recurrentActivation": (x, ops) => ops.hardSigmoid(x) };

// A layer of `cell` with weights from a seed, one op or unrolled (with `named` activations, theirs).
function layerOf(cell, unrolled, { named = false, ...options } = {}) {
    const width = (cell === "lstm" ? 4 : 3) * UNITS;
    const Kind = cell === "lstm" ? LSTM : GRU;
    return new Kind({
        "units": UNITS, ...(cell === "lstm" ? { "unitForgetBias": false } : {}), ...options,
        ...(named ? (unrolled ? NAMED_OWN : NAMED) : (unrolled ? OWN : {})),
        "kernelInitializer": new Given(numbers(FEATURES * width, 11)),
        "recurrentInitializer": new Given(numbers(UNITS * width, 12)),
        "biasInitializer": new Given(numbers(cell === "gru" ? 2 * width : width, 13))
    });
}

// A model of the layer (in Bidirectional with `bidirectional`), every output of it, and what it
// was given to compile; a Dense on the first output with `trained`, for a loss.
function modelOptions(cell, unrolled, options, { bidirectional = false, compile, trained = false } = {}) {
    const inputs = [new Input({ "shape": [STEPS, FEATURES] }), ...(options.mask ? [new Input({ "shape": [STEPS] })] : [])];
    const layer = layerOf(cell, unrolled, options);
    const made = (bidirectional ? new Bidirectional({ layer }) : layer).connect(...inputs);
    const outputs = Array.isArray(made) ? made : [made];
    if (!trained) {
        return { inputs, outputs, compile };
    }
    const output = new Dense({ "units": 1, "kernelInitializer": new Given(numbers(bidirectional ? 2 * UNITS : UNITS, 14)) }).connect(outputs[0]);
    return { inputs, "outputs": [output], compile, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }) };
}

// Every output of a model's prediction of X (and MASK), flat.
async function predictAll(model, masked) {
    const tensors = [new gw.data.Tensor(X, [BATCH, STEPS, FEATURES]), ...(masked ? [new gw.data.Tensor(MASK, [BATCH, STEPS])] : [])];
    const predicted = await model.predict(tensors.length === 1 ? tensors[0] : tensors);
    const values = [];
    for (const output of Array.isArray(predicted) ? predicted : [predicted]) {
        values.push(await output.data());
        output.dispose();
    }
    tensors.forEach((tensor) => tensor.dispose());
    return values;
}

// The ops of a model's graph, by name.
function opsOf(options) {
    const built = buildModel(options, { "predictsOnly": true });
    try {
        return new Set(built.graph.nodes.map((node) => node.op));
    } finally {
        built.release?.();
    }
}

test("an LSTM and a GRU are one op, whose predictions are those of the layer unrolled, bit for bit, also in Bidirectional and under precision plans", async () => {
    const kinds = [
        ["plain", {}], ["in Bidirectional", { "bidirectional": true }], ["bfloat16", { "compile": { "precision": "bfloat16" } }], ["float16", { "compile": { "precision": "float16" } }],
        ["of other activations", { "named": true }]
    ];
    for (const cell of ["lstm", "gru"]) {
        const graphOps = [opsOf(modelOptions(cell, false, {})), opsOf(modelOptions(cell, false, { "named": true })), opsOf(modelOptions(cell, true, {}))];
        assert.ok(graphOps[0].has(cell) && graphOps[1].has(cell) && !graphOps[2].has(cell), `${cell}: one op, and unrolled with activations of its own`);
        for (const [goBackwards, mask, returnSequences] of [[false, false, true], [true, false, false], [false, true, false], [true, true, true]]) {
            for (const [kind, extra] of kinds) {
                if (extra.bidirectional && goBackwards) {
                    continue;
                }
                const options = { goBackwards, mask, returnSequences, "returnState": true, "named": extra.named === true };
                const one = await gw.model.create(modelOptions(cell, false, options, extra));
                const unrolled = await gw.model.create(modelOptions(cell, true, options, extra));
                const [made, expected] = [await predictAll(one, mask), await predictAll(unrolled, mask)];
                assert.equal(made.length, expected.length);
                made.forEach((values, index) => assertSameValues(values, expected[index], `${cell} ${kind}, goBackwards ${goBackwards}, mask ${mask}, output ${index}`));
                await Promise.all([one.dispose(), unrolled.dispose()]);
            }
        }
    }
});

test("a GRU without resetAfter or without a bias, and an LSTM of leakyRelu, are unrolled as before", () => {
    const unrolled = [
        new GRU({ "units": UNITS, "resetAfter": false }),
        new GRU({ "units": UNITS, "useBias": false }),
        new LSTM({ "units": UNITS, "activation": "leakyRelu" })
    ];
    for (const layer of unrolled) {
        const input = new Input({ "shape": [STEPS, FEATURES] });
        const found = opsOf({ "inputs": [input], "outputs": [layer.connect(input)] });
        assert.ok(!found.has("lstm") && !found.has("gru"), layer.name);
    }
});

test("a sequence of float64 into weights of float32, as a model in compile's float64 is built, is unrolled as before, and calculates in float64", async () => {
    for (const cell of ["lstm", "gru"]) {
        const width = (cell === "lstm" ? 4 : 3) * UNITS;
        // The weights as the layer keeps them: layerOf()'s, rounded to float32 where it makes them.
        const [kernel, recurrent, bias] = [[FEATURES * width, 11], [UNITS * width, 12], [(cell === "gru" ? 2 : 1) * width, 13]].map(([count, seed]) => numbers(count, seed).map(Math.fround));
        const expected = referenceRecurrent(cell, X, [BATCH, STEPS, FEATURES], UNITS, { kernel, recurrent, bias }).flatMap(({ outputs }) => outputs.flat());
        for (const compile of [undefined, { "precision": "float64" }]) {
            const made = () => {
                const input = new Input({ "shape": [STEPS, FEATURES], "dtype": "float64" });
                return { "inputs": [input], "outputs": [layerOf(cell, false, { "returnSequences": true }).connect(input)], compile };
            };
            assert.ok(!opsOf(made()).has(cell), `${cell}: unrolled`);
            const model = await gw.model.create(made());
            const input = new gw.data.Tensor(X, [BATCH, STEPS, FEATURES], { "dtype": "float64" });
            const output = await model.predict(input);
            assert.equal(output.dtype, "float64");
            assertClose(await output.data(), expected, 1e-14);
            [input, output].forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
    }
});

test("a model saved with its recurrent layers unrolled, as before the op, loads and predicts what the op predicts", async () => {
    for (const cell of ["lstm", "gru"]) {
        const options = { "mask": true, "returnSequences": true };
        const saved = await gw.model.create(modelOptions(cell, true, options));
        const loaded = await gw.model.import(await exportBytes(saved));
        const one = await gw.model.create(modelOptions(cell, false, options));
        const [expected] = await predictAll(one, true);
        assertSameValues((await predictAll(loaded, true))[0], expected, cell);
        // Saved again, the op's model keeps its op, and predicts the same.
        const again = await gw.model.import(await exportBytes(one));
        assertSameValues((await predictAll(again, true))[0], expected, `${cell}, the op saved`);
        await Promise.all([saved.dispose(), loaded.dispose(), one.dispose(), again.dispose()]);
    }
});

test("trained, an LSTM and a GRU of one op follow the layer unrolled within float32's roundings", async () => {
    const sample = (index) => ({
        "x": [
            new gw.data.Tensor(X.slice(index * STEPS * FEATURES, (index + 1) * STEPS * FEATURES), [STEPS, FEATURES]),
            new gw.data.Tensor(MASK.slice(index * STEPS, (index + 1) * STEPS), [STEPS])
        ],
        "y": new gw.data.Tensor(numbers(STEPS, 20 + index, 1), [STEPS, 1])
    });
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": BATCH });
    dataset.add(0, 1, 2);
    for (const cell of ["lstm", "gru"]) {
        for (const bidirectional of [false, true]) {
            const options = { "goBackwards": !bidirectional, "mask": true, "returnSequences": true };
            const weights = [];
            for (const unrolled of [false, true]) {
                const model = await gw.model.create(modelOptions(cell, unrolled, options, { "trained": true, bidirectional }));
                await model.fit(dataset, { "epochs": 4 });
                const tensors = await model.getWeights();
                weights.push(await Promise.all(Object.values(tensors).map(async (tensor) => Array.from(await tensor.data()))));
                Object.values(tensors).forEach((tensor) => tensor.dispose());
                await model.dispose();
            }
            assert.equal(weights[0].length, weights[1].length);
            weights[0].forEach((values, index) => assertClose(values, weights[1][index], 1e-6));
        }
    }
});

// The most that two weights' values differ by, in steps of bfloat16 (2 ** -7 of the larger of
// `b` and 1 / 64, so that values near 0 are not held to finer steps than the others).
const stepsApart = (a, b) => Math.max(...a.map((value, index) => Math.abs(value - b[index]) / (2 ** -7 * Math.max(Math.abs(b[index]), 2 ** -6))));

test("trained under a bfloat16 plan, an LSTM and a GRU of one op follow the layer unrolled within bfloat16's roundings", async () => {
    const sample = (index) => ({
        "x": [
            new gw.data.Tensor(X.slice(index * STEPS * FEATURES, (index + 1) * STEPS * FEATURES), [STEPS, FEATURES]),
            new gw.data.Tensor(MASK.slice(index * STEPS, (index + 1) * STEPS), [STEPS])
        ],
        "y": new gw.data.Tensor(numbers(STEPS, 20 + index, 1), [STEPS, 1])
    });
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": BATCH });
    dataset.add(0, 1, 2);
    const valuesOf = async (model) => {
        const tensors = await model.getWeights();
        const values = await Promise.all(Object.values(tensors).map(async (tensor) => Array.from(await tensor.data())));
        Object.values(tensors).forEach((tensor) => tensor.dispose());
        return values;
    };
    for (const cell of ["lstm", "gru"]) {
        const trained = [];
        for (const unrolled of [false, true]) {
            const options = modelOptions(cell, unrolled, { "mask": true, "returnSequences": true }, { "trained": true, "compile": { "precision": "bfloat16" } });
            // SGD, whose steps are the gradients' own, large enough that every weight moves many steps.
            const model = await gw.model.create({ ...options, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) });
            const before = await valuesOf(model);
            await model.fit(dataset, { "epochs": 4 });
            const after = await valuesOf(model);
            after.forEach((values, index) => assert.ok(stepsApart(values, before[index]) > 30, `${cell}: weight ${index} moved`));
            trained.push(after);
            await model.dispose();
        }
        // The recurrent kernel's gradient summed by one product rounds otherwise: 1.5 steps at most.
        trained[0].forEach((values, index) => assert.ok(stepsApart(values, trained[1][index]) <= 2, `${cell}: weight ${index}, ${stepsApart(values, trained[1][index])} steps apart`));
    }
});
