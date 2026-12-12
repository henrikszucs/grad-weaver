// Model.summary() (src/model/summary.js): the layers, their output shapes and weights, of a model
// made from layers and of one that was loaded; shared weights count once; and the table.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { exportBytes } from "../../helpers/models.js";
import { weightsModel } from "../../helpers/weight-models.js";

const { layers: L } = gw;
const brief = ({ layers }) => layers.map(({ name, type, outputShapes, parameters }) => [name, type, outputShapes, parameters]);
const create = (inputs, outputs) => gw.model.create({ inputs, outputs, "losses": outputs.map(() => new gw.losses.MeanSquaredError()), "optimizer": new gw.optimizers.Adam() });

test("summary() lists the layers with their types, output shapes and weights, and prints a table", async () => {
    const model = await weightsModel({ "plan": false });
    const summary = model.summary();
    assert.deepEqual(brief(summary), [
        ["values", "input", [["batch", 8]], 0],
        ["hidden", "dense", [["batch", 6]], 54],
        ["normal", "batchNormalization", [["batch", 6]], 24],
        ["middle", "dense", [["batch", 5]], 35],
        ["dropped", "dropout", [["batch", 5]], 0],
        ["scores", "dense", [["batch", 2]], 12]
    ]);
    assert.equal(summary.parameters, 125);
    assert.equal(summary.trainableParameters, 113);
    assert.deepEqual(summary.layers[1].weights, [
        { "name": "hidden/kernel", "shape": [8, 6], "dtype": "float32", "trainable": true },
        { "name": "hidden/bias", "shape": [6], "dtype": "float32", "trainable": true }
    ]);
    assert.equal(String(summary), [
        "Layer    Type                Output      Parameters",
        "---------------------------------------------------",
        "values   input               [batch, 8]           0",
        "hidden   dense               [batch, 6]          54",
        "normal   batchNormalization  [batch, 6]          24",
        "middle   dense               [batch, 5]          35",
        "dropped  dropout             [batch, 5]           0",
        "scores   dense               [batch, 2]          12",
        "",
        "Parameters: 125 (113 trainable, 12 not trainable)"
    ].join("\n"));
    assert.equal(JSON.parse(JSON.stringify(summary)).layers[1].outputShapes[0][0], "batch");
    await model.dispose();
    assert.throws(() => model.summary(), /disposed/);
});

test("a loaded model has the same summary but the types, which its file does not hold", async () => {
    const model = await weightsModel({ "plan": false });
    const loaded = await gw.model.import(await exportBytes(model));
    const summary = loaded.summary();
    assert.deepEqual({ ...summary }, { ...model.summary(), "layers": model.summary().layers.map((layer) => ({ ...layer, "type": null })) });
    assert.match(String(summary), /^Layer +Output +Parameters\n/);
    // A quantized file's codes and scales are its parameters; none of them trains.
    const quantized = await gw.model.import(await exportBytes(model, { "quantize": "int8" }));
    assert.deepEqual(quantized.summary().layers[1].weights.map(({ name, dtype, trainable }) => [name, dtype, trainable]), [
        ["hidden/kernel/codes", "int8", false], ["hidden/kernel/scale", "float32", false], ["hidden/bias", "float32", true]
    ]);
    await Promise.all([model, loaded, quantized].map((each) => each.dispose()));
});

test("a compile precision and a model in sections keep the summary of the layers", async () => {
    const narrow = await weightsModel({ "plan": false, "compile": { "precision": "bfloat16" } });
    const { layers } = narrow.summary();
    assert.deepEqual(layers.map(({ type }) => type), ["input", "dense", "batchNormalization", "dense", "dropout", "dense"]);
    assert.equal(layers[1].weights[0].dtype, "bfloat16");
    const id = await gw.backend.addResource({ "backend": "js" });
    const sections = await weightsModel({ "plan": false, "resources": [id], "distribution": "sections" });
    assert.equal(sections.summary().parameters, 125);
    await narrow.dispose();
    await sections.dispose();
    await gw.backend.removeResource(id);
});

// A layer of two outputs, [batch * 3, 2] and [batch, 6], and one that undoes the first.
class Two extends L.Layer {
    static typeName = "two";
    call([x], ops) {
        return [ops.reshape(x, [-1, 2]), ops.mul(x, 2)];
    }
}

class Back extends L.Layer {
    static typeName = "back";
    call([x], ops) {
        return ops.reshape(x, [-1, 6]);
    }
}

test("shared weights count once; several outputs, layers that calculate nothing and inputs that calculate", async () => {
    const first = new L.Dense({ "name": "first", "units": 6, "shape": [6] });
    const again = first.share({ "name": "again" }).connect(first);
    const same = new L.Dropout({ "name": "same", "rate": 0 }).connect(again);
    const two = new Two({ "name": "two" }).connect(same);
    const back = new Back({ "name": "back" }).connect(two.output(0));
    const model = await create([first], [back, two.output(1)]);
    const expected = [
        ["first", "dense", [["batch", 6]], 42],
        ["again", "dense", [["batch", 6]], 0],
        ["same", "dropout", [["batch", 6]], 0],
        ["two", "two", [["batch*3", 2], ["batch", 6]], 0],
        ["back", "back", [["batch", 6]], 0]
    ];
    assert.deepEqual(brief(model.summary()), expected);
    assert.equal(model.summary().parameters, 42);
    assert.match(String(model.summary()), /\[batch\*3, 2\], \[batch, 6\]/);
    // A layer that emits nothing leaves nothing in a file.
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(brief(loaded.summary()), expected.filter(([name]) => name !== "same").map(([name, , ...rest]) => [name, null, ...rest]));
    await loaded.dispose();
    await model.dispose();
});
