// Bidirectional: a recurrent layer forwards and a copy backwards, their outputs joined in every
// merge mode, with masks and states; the names of their weights and their own starting values;
// freezing; the layers it refuses. And recurrent models that train, save and load, and the
// "many-ops" warning of a layer unrolled over long sequences.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { chain, joined, passes, predict } from "../../helpers/layer-models.js";
import { Given, numbers, referenceRecurrent } from "../../helpers/recurrent-reference.js";

const { Bidirectional, LSTM, GRU, SimpleRNN, Dense, Input } = gw.layers;
const parts = () => ({ "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });

test("Bidirectional joins a layer forwards and its copy backwards, the backward outputs in the order of the steps", async () => {
    const [batch, steps, features, units] = [2, 4, 3, 2];
    const x = numbers(batch * steps * features, 5, 1);
    // The copy takes the same initializers: here the same weights, so the reference can use them.
    const weights = { "kernel": numbers(features * 4 * units, 50), "recurrent": numbers(units * 4 * units, 51), "bias": numbers(4 * units, 52) };
    const lstm = (options) => new LSTM({
        units, "unitForgetBias": false, ...options,
        "kernelInitializer": new Given(weights.kernel), "recurrentInitializer": new Given(weights.recurrent), "biasInitializer": new Given(weights.bias)
    });
    const forward = referenceRecurrent("lstm", x, [batch, steps, features], units, weights);
    const backward = referenceRecurrent("lstm", x, [batch, steps, features], units, { ...weights, "goBackwards": true });
    const merges = {
        "concat": (a, b) => [...a, ...b], "sum": (a, b) => a.map((value, index) => value + b[index]),
        "mul": (a, b) => a.map((value, index) => value * b[index]), "ave": (a, b) => a.map((value, index) => (value + b[index]) / 2)
    };
    for (const returnSequences of [false, true]) {
        for (const [mode, merge] of Object.entries(merges)) {
            const model = await chain([steps, features], new Bidirectional({ "layer": lstm({ returnSequences }), "mergeMode": mode }));
            const { shape, values } = await predict(model, [x, [batch, steps, features]]);
            const width = mode === "concat" ? 2 * units : units;
            assert.deepEqual(shape, returnSequences ? [batch, steps, width] : [batch, width]);
            const expected = forward.flatMap((sample, index) => (returnSequences
                ? sample.outputs.flatMap((output, step) => merge(output, backward[index].outputs[steps - 1 - step]))
                : merge(sample.outputs.at(-1), backward[index].outputs.at(-1))));
            assertClose(values, expected, 1e-5);
            await model.dispose();
        }
    }
    // mergeMode null: the two as outputs of their own; returnState: the forward states, then the backward ones.
    const layer = new Bidirectional({ "layer": lstm({ "returnState": true }), "mergeMode": null });
    const input = new Input({ "shape": [steps, features] });
    layer.connect(input);
    const outputs = [0, 1, 2, 3, 4, 5].map((index) => layer.output(index));
    const model = await gw.model.create({ "inputs": [input], outputs, "losses": outputs.map(() => new gw.losses.MeanSquaredError()), "optimizer": new gw.optimizers.Adam() });
    using tensor = new gw.data.Tensor(x, [batch, steps, features]);
    const predicted = await model.predict([tensor]);
    const expected = [
        forward.flatMap((sample) => sample.outputs.at(-1)), backward.flatMap((sample) => sample.outputs.at(-1)),
        forward.flatMap((sample) => sample.states[0]), forward.flatMap((sample) => sample.states[1]),
        backward.flatMap((sample) => sample.states[0]), backward.flatMap((sample) => sample.states[1])
    ];
    for (const [index, output] of predicted.entries()) {
        assertClose(Array.from(await output.data()), expected[index], 1e-5);
        output.dispose();
    }
    await model.dispose();
});

test("Bidirectional with a mask: each direction keeps its states through padding, and a masked step's outputs are zeros", async () => {
    const [batch, steps, features, units] = [2, 5, 2, 3];
    const x = numbers(batch * steps * features, 6, 1);
    const mask = [1, 1, 1, 0, 0, 0, 1, 0, 1, 1];
    const weights = { "kernel": numbers(features * 3 * units, 60), "recurrent": numbers(units * 3 * units, 61), "bias": numbers(6 * units, 62) };
    const make = (returnSequences) => new Bidirectional({
        "layer": new GRU({ units, returnSequences, "mask": true, "kernelInitializer": new Given(weights.kernel), "recurrentInitializer": new Given(weights.recurrent), "biasInitializer": new Given(weights.bias) })
    });
    for (const returnSequences of [true, false]) {
        const model = await joined([[steps, features], [steps]], (sequence, allowed) => make(returnSequences).connect(sequence, allowed), ["float32", "bool"]);
        const { values } = await predict(model, [x, [batch, steps, features]], [mask, [batch, steps], "bool"]);
        // With sequences, a masked step's outputs are zeros (Keras's Bidirectional); without, the
        // last output is each direction's last state, as it is for a layer alone.
        const zeroMasked = returnSequences;
        const forward = referenceRecurrent("gru", x, [batch, steps, features], units, { ...weights, mask, zeroMasked });
        const backward = referenceRecurrent("gru", x, [batch, steps, features], units, { ...weights, mask, zeroMasked, "goBackwards": true });
        const expected = forward.flatMap((sample, index) => (returnSequences
            ? sample.outputs.flatMap((output, step) => [...output, ...backward[index].outputs[steps - 1 - step]])
            : [...sample.outputs.at(-1), ...backward[index].outputs.at(-1)]));
        assertClose(values, expected, 1e-5);
        await model.dispose();
    }
});

test("Bidirectional names its layers' weights as Keras does, and they start with weights of their own", () => {
    const named = new Bidirectional({ "layer": new LSTM({ "units": 2, "name": "enc" }), "name": "bi" });
    const { after } = passes([3, 2], [named], numbers(6, 7), [1, 3, 2]);
    const names = Object.keys(after).filter((name) => !name.startsWith("optimizer/")).sort();
    assert.deepEqual(names, ["bi/backward_enc/bias", "bi/backward_enc/kernel", "bi/backward_enc/recurrentKernel", "bi/forward_enc/bias", "bi/forward_enc/kernel", "bi/forward_enc/recurrentKernel"]);
    assert.notDeepEqual(after["bi/backward_enc/kernel"], after["bi/forward_enc/kernel"]);
    assert.notDeepEqual(after["bi/backward_enc/recurrentKernel"], after["bi/forward_enc/recurrentKernel"]);
    assert.equal(named.backwardLayer.goBackwards, true);
    assert.equal(named.backwardLayer.units, 2);
    // A backward layer of one's own keeps its name, and may differ in all else.
    const own = new Bidirectional({ "layer": new GRU({ "units": 2, "name": "ahead" }), "backwardLayer": new SimpleRNN({ "units": 3, "goBackwards": true, "name": "back" }), "name": "both" });
    const result = passes([3, 2], [own], numbers(6, 8), [1, 3, 2]);
    assert.deepEqual(result.shape, [1, 5]);
    assert.ok("both/backward_back/kernel" in result.after && "both/forward_ahead/kernel" in result.after);
});

test("freezing Bidirectional freezes both its layers", () => {
    const layer = new LSTM({ "units": 2 });
    const wrapper = new Bidirectional({ layer, "trainable": false, "name": "frozen" });
    const input = new Input({ "shape": [3, 2] });
    const built = buildModel({ "inputs": [input], "outputs": [wrapper.connect(input)], ...parts() });
    assert.deepEqual([...built.graph.variables.values()].filter((variable) => variable.name.startsWith("frozen/")).map((variable) => variable.trainable), new Array(6).fill(false));
    assert.equal(wrapper.backwardLayer.trainable, false);
    built.release();
    assert.equal(layer.trainable, true);
});

test("Bidirectional refuses layers that cannot be its two directions", () => {
    assert.throws(() => new Bidirectional({ "layer": new Dense({ "units": 2 }) }), /"layer" must be a recurrent layer, such as new gw.layers.LSTM/);
    assert.throws(() => new Bidirectional({ "layer": new LSTM({ "units": 2, "goBackwards": true }) }), /its "layer" reads forwards, so it must not have goBackwards/);
    const layer = () => new LSTM({ "units": 2 });
    assert.throws(() => new Bidirectional({ "layer": layer(), "backwardLayer": layer() }), /its "backwardLayer" must read backwards, with goBackwards: true/);
    assert.throws(() => new Bidirectional({ "layer": layer(), "backwardLayer": new LSTM({ "units": 2, "goBackwards": true, "returnSequences": true }) }), /its two layers need the same "returnSequences"/);
    assert.throws(() => new Bidirectional({ "layer": layer(), "backwardLayer": new GRU({ "units": 2, "goBackwards": true, "mask": true }) }), /its two layers need the same "mask"/);
    assert.throws(() => new Bidirectional({ "layer": layer(), "mergeMode": "max" }), /"mergeMode" must be "concat", "sum", "mul", "ave" or null/);
    // Outputs joined element by element need one size (one unit would broadcast over four);
    // side by side, or as two outputs, they need not.
    const narrow = () => new GRU({ "units": 1, "goBackwards": true });
    for (const mergeMode of ["sum", "mul", "ave"]) {
        assert.throws(() => new Bidirectional({ "layer": new GRU({ "units": 4 }), "backwardLayer": narrow(), mergeMode, "name": "both" }), new RegExp(`Layer "both": with "mergeMode" "${mergeMode}" its two layers need the same "units", but they have 4 and 1`));
    }
    for (const mergeMode of ["concat", null]) {
        assert.doesNotThrow(() => new Bidirectional({ "layer": new GRU({ "units": 4 }), "backwardLayer": narrow(), mergeMode }));
    }
    const same = new LSTM({ "units": 2, "goBackwards": true });
    assert.throws(() => new Bidirectional({ "layer": new LSTM({ "units": 2 }), "backwardLayer": new Dense({ "units": 1 }) }), /"backwardLayer" must be a recurrent layer/);
    const connected = layer();
    connected.connect(new Input({ "shape": [3, 2] }));
    assert.throws(() => new Bidirectional({ "layer": connected }), /its "layer" must be a layer of its own/);
    assert.throws(() => new Bidirectional({ "layer": layer(), "backwardLayer": same.share() }), /its "backwardLayer" must be a layer of its own/);
});

test("recurrent models train, save and load, and predict the same", async () => {
    const tokens = new Input({ "shape": [6], "dtype": "int32" });
    const embedded = new gw.layers.Embedding({ "inputDim": 5, "outputDim": 4 }).connect(tokens);
    const allowed = new gw.layers.PaddingMask().connect(tokens);
    const both = new Bidirectional({ "layer": new LSTM({ "units": 3, "returnSequences": true, "mask": true }) }).connect(embedded, allowed);
    const last = new GRU({ "units": 3, "mask": true, "resetAfter": false }).connect(new SimpleRNN({ "units": 4, "returnSequences": true, "goBackwards": true }).connect(both), allowed);
    const model = await gw.model.create({ "inputs": [tokens], "outputs": [new Dense({ "units": 1 }).connect(last)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }) });
    // The target: how many 3s a sequence holds, after its padding of zeros.
    const sequence = (index) => Array.from({ "length": 6 }, (_, step) => (step >= 4 - (index % 3) ? (index * 7 + step * 3) % 4 + 1 : 0));
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(sequence(index), [6], { "dtype": "int32" }),
        "y": new gw.data.Tensor([sequence(index).filter((value) => value === 3).length], [1])
    }), { "batch": 4 });
    dataset.add(...Array.from({ "length": 16 }, (_, index) => index));
    const history = await model.fit(dataset, { "epochs": 10 });
    assert.ok(history.at(-1).losses.train[0] < history[0].losses.train[0] / 2, `loss ${history[0].losses.train[0]} to ${history.at(-1).losses.train[0]}`);
    const loaded = await gw.model.import(await exportBytes(model));
    const probe = [[...sequence(1), ...sequence(5)], [2, 6], "int32"];
    assert.deepEqual(await predict(loaded, probe), await predict(model, probe));
    await Promise.all([model.dispose(), loaded.dispose()]);
});

test("a layer unrolled over long sequences gets a many-ops warning, which a loaded model keeps; one op does not", async () => {
    // An activation of one's own: the layer is unrolled, its steps' cells ops of the graph.
    const own = (x, ops) => ops.tanh(x);
    const short = await chain([100, 1], new LSTM({ "units": 1, "activation": own }));
    const whole = await chain([600, 1], new LSTM({ "units": 1 }));
    for (const quiet of [short, whole]) {
        assert.deepEqual(quiet.diagnostics().filter((diagnostic) => diagnostic.code === "many-ops"), []);
    }
    const model = await chain([600, 1], new LSTM({ "units": 1, "name": "long", "activation": own }));
    const [warning] = model.diagnostics().filter((diagnostic) => diagnostic.code === "many-ops");
    assert.equal(warning.level, "warning");
    assert.deepEqual(warning.layers, ["long"]);
    assert.match(warning.message, /^Layer "long" is \d+ ops in each pass, which makes the model slow to compile, .* A recurrent layer that is not one op \(.*\) is unrolled into ops for every step of its sequences: shorter sequences make fewer\.$/);
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(loaded.diagnostics().filter((diagnostic) => diagnostic.code === "many-ops"), [warning]);
    await Promise.all([short.dispose(), whole.dispose(), model.dispose(), loaded.dispose()]);
});
