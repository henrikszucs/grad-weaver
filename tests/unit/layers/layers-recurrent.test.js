// SimpleRNN, LSTM and GRU: Keras's equations, forwards and backwards, of the last step or of every
// step; masks; their states as outputs; their weights, names and starting values; the inputs they
// refuse; and the Orthogonal initializer their recurrent kernels start with.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { assertClose } from "../../helpers/helpers.js";
import { chain, joined, passes } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";
import { Given, numbers, referenceRecurrent } from "../../helpers/recurrent-reference.js";

const { SimpleRNN, LSTM, GRU, Input } = gw.layers;
const KINDS = { "simple": SimpleRNN, "lstm": LSTM, "gru": GRU, "gruBefore": GRU };
const GATES = { "simple": 1, "lstm": 4, "gru": 3, "gruBefore": 3 };

// A layer of `cell` with weights from `seed`, and those weights as the reference takes them.
function withWeights(cell, units, features, seed, options = {}) {
    const width = GATES[cell] * units;
    const weights = {
        "kernel": numbers(features * width, seed),
        "recurrent": numbers(units * width, seed + 1),
        "bias": numbers(cell === "gru" ? 2 * width : width, seed + 2)
    };
    const own = cell === "lstm" ? { "unitForgetBias": false } : (cell === "gruBefore" ? { "resetAfter": false } : {});
    const layer = new KINDS[cell]({
        units, ...own, ...options,
        "kernelInitializer": new Given(weights.kernel),
        "recurrentInitializer": new Given(weights.recurrent),
        "biasInitializer": new Given(weights.bias)
    });
    return { layer, weights };
}

// Every output of a model's prediction, flat.
async function predictAll(model, ...inputs) {
    const tensors = inputs.map(([values, shape, dtype = "float32"]) => new gw.data.Tensor(values, shape, { dtype }));
    const outputs = await model.predict(tensors);
    const result = [];
    for (const output of outputs) {
        result.push({ "shape": output.shape, "values": Array.from(await output.data()) });
    }
    [...tensors, ...outputs].forEach((tensor) => tensor.dispose());
    return result;
}

test("SimpleRNN, LSTM and GRU compute Keras's equations, forwards and backwards, for the last step or every step", async () => {
    const [batch, steps, features, units] = [2, 4, 3, 3];
    const x = numbers(batch * steps * features, 1, 1);
    for (const cell of Object.keys(KINDS)) {
        for (const goBackwards of [false, true]) {
            for (const returnSequences of [false, true]) {
                const { layer, weights } = withWeights(cell, units, features, 10, { goBackwards, returnSequences });
                const model = await chain([steps, features], layer);
                const [{ shape, values }] = await predictAll(model, [x, [batch, steps, features]]);
                const expected = referenceRecurrent(cell, x, [batch, steps, features], units, { ...weights, goBackwards });
                assert.deepEqual(shape, returnSequences ? [batch, steps, units] : [batch, units]);
                assertClose(values, expected.flatMap(({ outputs }) => (returnSequences ? outputs.flat() : outputs.at(-1))), 1e-5);
                await model.dispose();
            }
        }
    }
});

test("returnState gives the states after the last step: an LSTM's output and its cell, a GRU's output", async () => {
    const [batch, steps, features, units] = [3, 5, 2, 4];
    const x = numbers(batch * steps * features, 2, 1);
    for (const cell of ["lstm", "gru", "simple"]) {
        const { layer, weights } = withWeights(cell, units, features, 20, { "returnState": true, "returnSequences": true });
        const input = new Input({ "shape": [steps, features] });
        layer.connect(input);
        const outputs = (cell === "lstm" ? [0, 1, 2] : [0, 1]).map((index) => layer.output(index));
        const model = await gw.model.create({ "inputs": [input], outputs, "losses": outputs.map(() => new gw.losses.MeanSquaredError()), "optimizer": new gw.optimizers.Adam() });
        const predicted = await predictAll(model, [x, [batch, steps, features]]);
        const expected = referenceRecurrent(cell, x, [batch, steps, features], units, weights);
        assertClose(predicted[0].values, expected.flatMap(({ outputs: each }) => each.flat()), 1e-5);
        predicted.slice(1).forEach(({ shape, values }, state) => {
            assert.deepEqual(shape, [batch, units]);
            assertClose(values, expected.flatMap(({ states }) => states[state]), 1e-5);
        });
        // The output state is the last step's output.
        assert.deepEqual(predicted[1].values, predicted[0].values.filter((_, index) => Math.floor(index / units) % steps === steps - 1));
        await model.dispose();
    }
});

test("a mask keeps the states through padding, and a masked step's output is the output before it", async () => {
    const [batch, steps, features, units] = [3, 5, 2, 3];
    const x = numbers(batch * steps * features, 3, 1);
    // Padding at the end, at the start (the output is zeros until the first real step), and inside.
    const mask = [1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1];
    for (const cell of ["lstm", "gru", "simple"]) {
        for (const [goBackwards, dtype] of [[false, "float32"], [true, "bool"]]) {
            const { layer, weights } = withWeights(cell, units, features, 30, { "mask": true, "returnSequences": true, goBackwards });
            const model = await joined([[steps, features], [steps]], (sequence, allowed) => layer.connect(sequence, allowed), ["float32", dtype]);
            const [{ values }] = await predictAll(model, [x, [batch, steps, features]], [mask, [batch, steps], dtype]);
            const expected = referenceRecurrent(cell, x, [batch, steps, features], units, { ...weights, mask, goBackwards });
            assertClose(values, expected.flatMap(({ outputs }) => outputs.flat()), 1e-5);
            await model.dispose();
        }
    }
    // A step whose padding is any number but 0 is real: masks of numbers mean what the attention's do.
    const { layer, weights } = withWeights("lstm", units, features, 31, { "mask": true });
    const model = await joined([[steps, features], [steps]], (sequence, allowed) => layer.connect(sequence, allowed));
    const [{ values }] = await predictAll(model, [x, [batch, steps, features]], [mask.map((value, index) => value * (index % 3 === 0 ? -2.5 : 1)), [batch, steps]]);
    assertClose(values, referenceRecurrent("lstm", x, [batch, steps, features], units, { ...weights, mask }).flatMap(({ outputs }) => outputs.at(-1)), 1e-5);
    await model.dispose();
});

test("the weights are named, shaped and started as in Keras: Orthogonal recurrent kernels, an LSTM's forget bias at 1", () => {
    const shapes = (layer, features) => {
        const { after } = passes([4, features], [layer], numbers(4 * features, 4), [1, 4, features]);
        return Object.fromEntries(Object.entries(after).filter(([name]) => !name.startsWith("optimizer/")).map(([name, values]) => [name.split("/").at(-1), values]));
    };
    const lstm = shapes(new LSTM({ "units": 3, "name": "lstm" }), 2);
    assert.equal(lstm.kernel.length, 2 * 12);
    assert.deepEqual(lstm.bias, [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]);
    // [3, 12]: three orthonormal rows.
    for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) {
            const dot = lstm.recurrentKernel.slice(a * 12, a * 12 + 12).reduce((sum, value, index) => sum + value * lstm.recurrentKernel[b * 12 + index], 0);
            assert.ok(Math.abs(dot - (a === b ? 1 : 0)) < 1e-6, `rows ${a} and ${b}: ${dot}`);
        }
    }
    assert.deepEqual(shapes(new LSTM({ "units": 2, "unitForgetBias": false }), 1).bias, new Array(8).fill(0));
    const gru = shapes(new GRU({ "units": 2 }), 3);
    assert.deepEqual([gru.kernel.length, gru.recurrentKernel.length, gru.bias.length], [18, 12, 12]);
    assert.equal(shapes(new GRU({ "units": 2, "resetAfter": false }), 3).bias.length, 6);
    const simple = shapes(new SimpleRNN({ "units": 2, "useBias": false }), 3);
    assert.deepEqual(Object.keys(simple).sort(), ["kernel", "recurrentKernel"]);
    assert.match(new SimpleRNN({ "units": 1 }).name, /^simpleRnn_\d+$/);
    assert.match(new LSTM({ "units": 1 }).name, /^lstm_\d+$/);
    assert.match(new GRU({ "units": 1 }).name, /^gru_\d+$/);
});

test("recurrentBias: an LSTM's and a SimpleRNN's two biases, the input's and the state's, as PyTorch's, which add up to one", async () => {
    const [units, features, steps] = [2, 3, 4];
    for (const [Kind, gates] of [[LSTM, 4], [SimpleRNN, 1]]) {
        const width = gates * units;
        const kernel = numbers(features * width, 11), recurrent = numbers(units * width, 12);
        // Eighths, which float32 holds and adds exactly: the rows' sum is the one bias, bit for bit.
        const rows = Array.from({ "length": 2 * width }, (_, index) => ((index * 5) % 7 - 3) / 8);
        const own = Kind === LSTM ? { "unitForgetBias": false } : {};
        const make = (options, bias) => new Kind({ units, ...own, ...options, "returnSequences": true, "kernelInitializer": new Given(kernel), "recurrentInitializer": new Given(recurrent), "biasInitializer": new Given(bias) });
        const two = make({ "recurrentBias": true }, rows);
        const one = make({}, rows.slice(0, width).map((value, index) => value + rows[width + index]));
        const x = numbers(2 * steps * features, 13);
        const [apart, summed] = [two, one].map((layer) => passes([steps, features], [layer], x, [2, steps, features]));
        assert.deepEqual(apart.training, summed.training, Kind.className);
        assert.deepEqual(two.bias.shape, [2, width]);
    }
    // unitForgetBias puts its 1 in the input's row; the state's starts from biasInitializer.
    const { after } = passes([4, 2], [new LSTM({ "units": 3, "recurrentBias": true, "name": "lstm" })], numbers(8, 4), [1, 4, 2]);
    assert.deepEqual(after["lstm/bias"], [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, ...new Array(12).fill(0)]);
    // Bidirectional's backward layer, made from the forward one, has the two too.
    assert.equal(new gw.layers.Bidirectional({ "layer": new LSTM({ "units": 2, "recurrentBias": true }) }).backwardLayer.recurrentBias, true);
    assert.throws(() => new GRU({ "units": 2, "recurrentBias": true }), /gw\.layers\.GRU has no option "recurrentBias"/);
    assert.throws(() => new LSTM({ "units": 2, "recurrentBias": 1 }), /"recurrentBias" must be true or false/);
    const model = await chain([3, 2], new LSTM({ "units": 2, "recurrentBias": true, "name": "rnn" }));
    await assert.rejects(exportBytes(model, { "format": "keras" }), /layer "rnn" has "recurrentBias" true, which Keras's LSTM has no option for/);
    await model.dispose();
});

test("the recurrent layers refuse what they cannot read", async () => {
    assert.throws(() => new LSTM({ "units": 0 }), /"units" must be a positive integer/);
    assert.throws(() => new GRU({ "units": 2, "recurrentInitializer": "orthogonal" }), /"recurrentInitializer" must be an initializer, e.g. new gw.initializers.Orthogonal\(\)/);
    assert.throws(() => new LSTM({ "units": 2, "recurrentActivation": "nope" }), /Unknown activation "nope"/);
    assert.throws(() => new SimpleRNN({ "units": 2, "resetAfter": true }), /gw.layers.SimpleRNN has no option "resetAfter"/);
    await assert.rejects(chain([4], new LSTM({ "units": 2 })), /takes sequences \[batch, steps, features\] of one step or more, but got an input of \[4\]/);
    await assert.rejects(chain([2, 3, 4], new GRU({ "units": 2 })), /takes sequences \[batch, steps, features\]/);
    await assert.rejects(chain([3, 2], new LSTM({ "units": 2, "mask": true })), /takes a sequence and then its mask, but 1 is connected/);
    await assert.rejects(joined([[3, 2], [3]], (a, b) => new LSTM({ "units": 2 }).connect(a, b)), /takes one sequence, but 2 are connected/);
    await assert.rejects(joined([[3, 2], [4]], (a, b) => new LSTM({ "units": 2, "mask": true }).connect(a, b)), /its mask must be \[3\] \(one value per step\) besides the batch dimension, but it is \[4\]/);
    await assert.rejects(joined([[3, 2]], (a) => new SimpleRNN({ "units": 2 }).connect(a), ["int32"]), /takes float sequences \[batch, steps, features\], but got \[batch, 3, 2\] of int32/);
});

test("Orthogonal: orthonormal columns, or rows where there are fewer rows, times the gain, the same from the same seed", () => {
    for (const [shape, gain] of [[[4, 4], 1], [[6, 3], 1], [[3, 6], 2], [[2, 2, 6], 0.5]]) {
        const values = new gw.initializers.Orthogonal({ gain, "seed": 7 }).initialize(shape, new Random(7, "orthogonal"));
        const rows = shape.slice(0, -1).reduce((a, b) => a * b, 1);
        const columns = shape.at(-1);
        // The smaller side is orthonormal: QᵀQ = gain² I.
        const [count, length, at] = rows >= columns ? [columns, rows, (vector, index) => values[index * columns + vector]] : [rows, columns, (vector, index) => values[vector * columns + index]];
        for (let a = 0; a < count; a++) {
            for (let b = 0; b < count; b++) {
                let dot = 0;
                for (let index = 0; index < length; index++) {
                    dot += at(a, index) * at(b, index);
                }
                assert.ok(Math.abs(dot - (a === b ? gain * gain : 0)) < 1e-12, `${shape}: ${a}, ${b}: ${dot}`);
            }
        }
        assert.deepEqual(new gw.initializers.Orthogonal({ gain }).initialize(shape, new Random(7, "orthogonal")), values);
    }
    assert.throws(() => new gw.initializers.Orthogonal().initialize([5], new Random(0)), /Orthogonal starts matrices, of at least two dimensions, but got a shape \[5\]/);
    assert.throws(() => new gw.initializers.Orthogonal({ "gain": Infinity }), /finite number "gain"/);
    assert.throws(() => new gw.initializers.Orthogonal({ "scale": 2 }), /gw.initializers.Orthogonal has no option "scale"/);
});
