// What gw.layers.Nested refuses (docs/plans/done/2026-12-31-nested-models.md, step 1): something
// other than a model; a model disposed before the model that holds it is created, or before its
// weights are read; sources of the wrong count, shape or dtype, and a batch dimension merged with
// the steps (TimeDistributed); options it does not have or of the wrong kind; and a pass that reads
// a graph input that a Nested layer does not feed.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { numbers, trainedModel } from "../../helpers/computation-models.js";
import { nestedModel } from "../../helpers/nested-models.js";

const L = gw.layers;
const mse = () => new gw.losses.MeanSquaredError();
const sgd = () => new gw.optimizers.SGD({ "learningRate": 0.1 });

// A model whose output is `layer` connected to new inputs of `shapes` (and `dtype`).
function holding(layer, shapes, dtype = "float32") {
    const inputs = shapes.map((shape) => new L.Input({ shape, dtype }));
    return gw.model.create({ inputs, "outputs": [layer.connect(...inputs)], "losses": [mse()], "optimizer": sgd() });
}

// The names of the layers of `model` as its summary() lists them.
const layerNames = (model) => model.summary().layers.map(({ name }) => name);

test("a Nested layer holds a model, and its options are checked where it is created", async () => {
    const held = await trainedModel("dense");
    for (const model of [undefined, {}, new L.Dense({ "units": 1 })]) {
        assert.throws(() => new L.Nested({ model }), /"model" must be a model, made by gw\.model\.create\(\) or gw\.model\.import\(\)/);
    }
    assert.throws(() => new L.Nested(null), /Layer options must be an object/);
    assert.throws(() => new L.Nested({ "model": held, "units": 3 }), /gw\.layers\.Nested has no option "units"/);
    assert.throws(() => new L.Nested({ "model": held, "shape": [6] }), /a Nested layer takes no "shape" or "dtype"/);
    assert.throws(() => new L.Nested({ "model": held, "dtype": "float64" }), /a Nested layer takes no "shape" or "dtype"/);
    assert.throws(() => new L.Nested({ "model": held, "trainable": "yes" }), /"trainable" must be true, false, or a function of a weight's name/);
    assert.throws(() => new L.Nested({ "model": held, "training": 1 }), /"training" must be true or false/);
    for (const outputs of ["dense", [], [""], [3]]) {
        assert.throws(() => new L.Nested({ "model": held, outputs }), /"outputs" must be an array of layer names of the model it holds/);
    }
    const [name] = layerNames(held).slice(-1);
    assert.throws(() => new L.Nested({ "model": held, "outputs": [name, name] }), /"outputs" names a layer twice/);
    // A function's answer is true or false, for each weight it is asked about.
    await assert.rejects(nestedModel(held, { "trainable": () => "yes" }), /Layer "held": its "trainable" function returned "yes" for the weight "[^"]+", but it must return true or false/);
    await assert.rejects(nestedModel(held, { "trainable": () => 1 }), /returned 1 for the weight/);
    await held.dispose();
});

test("a Nested layer refuses a model disposed before the model that holds it is created", async () => {
    const held = await trainedModel("dense");
    const layer = new L.Nested({ "name": "late", "model": held });
    await held.dispose();
    await assert.rejects(holding(layer, [[6]]), /Layer "late" holds a model that was disposed: a Nested layer holds a model while the model that holds the layer is created/);
    // A layer made after the model was disposed, too: it is still a model.
    await assert.rejects(holding(new L.Nested({ "name": "later", "model": held }), [[6]]), /Layer "later" holds a model that was disposed/);
});

test("a Nested layer refuses a model disposed after the model that holds it was built, before its weights were read", async () => {
    const held = await trainedModel("dense");
    const layer = new L.Nested({ "name": "copied", "model": held });
    // The held model's fit() waits until the layer was built, so that the layer reads its plan;
    // dispose() is called after it, before the weights are read (in the held model's call queue).
    let built;
    const whenBuilt = new Promise((resolve) => {
        built = resolve;
    });
    const build = layer.build;
    layer.build = function () {
        build.call(this);
        built();
    };
    const samples = new gw.data.Dataset(async (k) => {
        await whenBuilt;
        return { "x": new gw.data.Tensor(numbers(6, k), [6]), "y": new gw.data.Tensor(numbers(3, k + 9), [3]) };
    }, { "batch": 2 });
    samples.add(...Array.from({ "length": 4 }, (_, k) => k));
    const fitting = held.fit(samples, { "epochs": 1 });
    const creating = holding(layer, [[6]]);
    const disposing = held.dispose();
    // Should creating fail before the layer was built, the fit must not wait for it.
    creating.catch(built);
    await assert.rejects(creating, /Layer "copied" holds a model that was disposed before its weights were copied: dispose it once the model that holds the layer is created/);
    await Promise.all([fitting, disposing]);
});

test("a Nested layer takes one source per input of its model that its outputs use, of its shape and dtype", async () => {
    const two = await trainedModel("two");
    await assert.rejects(holding(new L.Nested({ "model": two }), [[3]]), /Layer "nested_\d+" takes 2 input\(s\), one for each input of the model it holds that its outputs use \("input_\d+", "input_\d+"\), but 1 are connected to it/);
    await assert.rejects(holding(new L.Nested({ "model": two }), [[3], [2], [2]]), /takes 2 input\(s\).*but 3 are connected to it/);
    // Cut at its first output, which reads its first input alone: one source.
    const first = layerNames(two).find((name) => name.startsWith("dense"));
    await assert.rejects(holding(new L.Nested({ "model": two, "outputs": [first] }), [[3], [2]]), /takes 1 input\(s\), one for each input of the model it holds that its outputs use \("input_\d+"\), but 2 are connected to it/);
    const dense = await trainedModel("dense");
    await assert.rejects(holding(new L.Nested({ "model": dense }), [[5]]), /its input 0 is the model's input "input_\d+", which takes values of shape \[batch, 6\], but got \[batch, 5\]/);
    await assert.rejects(holding(new L.Nested({ "model": dense }), [[6]], "float64"), /its input 0 is the model's input "input_\d+", which takes float32 values, but got float64/);
    // A layer that holds it merges its batch dimension with the steps (TimeDistributed).
    const steps = new L.TimeDistributed({ "layer": new L.Nested({ "model": dense }) });
    await assert.rejects(holding(steps, [[4, 6]]), /which takes values of shape \[batch, 6\], but got \[batch\*4, 6\]/);
    await Promise.all([two.dispose(), dense.dispose()]);
});

test("a Nested layer refuses a model whose passes read a graph input that it does not feed", async () => {
    // A layer of one's own that reads a graph input of its own, made once for all its passes.
    class Offset extends L.Layer {
        call([x], ops) {
            this.offset ??= ops.input("extra:offset", [], "float32");
            return ops.add(x, this.offset);
        }
    }
    const input = new L.Input({ "shape": [3] });
    const held = await gw.model.create({ "inputs": [input], "outputs": [new Offset({ "name": "offset" }).connect(input)], "losses": [mse()], "optimizer": sgd() });
    await assert.rejects(holding(new L.Nested({ "name": "reads", "model": held }), [[3]]), /Layer "reads": the passes of the model it holds read the graph input "extra:offset", which a Nested layer does not feed/);
    await held.dispose();
});
