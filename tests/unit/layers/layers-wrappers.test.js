// TimeDistributed: a layer applied to every step of a sequence with the same weights, the names
// of its layer's variables, nesting, freezing, the layers it refuses to hold, giving its layer
// back with the model, and saving.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { chain, passes, predict } from "../../helpers/layer-models.js";

const { TimeDistributed, Dense, Conv2D, Flatten } = gw.layers;
const count = (length, from = 0) => Array.from({ length }, (_, index) => index + from);

test("TimeDistributed applies its layer to every step, with weights named after it", () => {
    // Two samples of 3 steps of 4 features; Dense of 2 units, its kernel [4, 2] and bias [2].
    const values = count(24).map((index) => Math.sin(index));
    const kernel = [1, 0, 0, 1, -1, 2, 0.5, 0.5];
    const bias = [0.25, -1];
    const layer = new TimeDistributed({ "layer": new Dense({ "units": 2, "name": "d" }), "name": "td" });
    const result = passes([3, 4], [layer], values, [2, 3, 4], { "variables": { "td/d/kernel": kernel, "td/d/bias": bias } });
    assert.deepEqual(result.shape, [2, 3, 2]);
    const expected = count(6).flatMap((step) => count(2).map((unit) => bias[unit] + count(4).reduce((sum, feature) => sum + values[step * 4 + feature] * kernel[feature * 2 + unit], 0)));
    assertClose(result.training, expected);
    assert.deepEqual(Object.keys(result.after).filter((name) => !name.startsWith("optimizer/")).sort(), ["td/d/bias", "td/d/kernel"]);
    assert.match(layer.name, /^td$/);
    assert.match(new TimeDistributed({ "layer": new Dense({ "units": 1 }) }).name, /^timeDistributed_\d+$/);
});

test("TimeDistributed of a Conv2D gives every frame of a video the same convolution", async () => {
    const model = await chain([2, 4, 4, 1], new TimeDistributed({ "layer": new Conv2D({ "filters": 3, "kernelSize": 3 }) }));
    // Two frames alike, and a third sample's frames different.
    const frame = count(16).map((index) => Math.cos(index));
    const { shape, values } = await predict(model, [[...frame, ...frame, ...frame, ...count(16)], [2, 2, 4, 4, 1]]);
    assert.deepEqual(shape, [2, 2, 2, 2, 3]);
    assert.deepEqual(values.slice(12, 24), values.slice(0, 12));
    assert.deepEqual(values.slice(24, 36), values.slice(0, 12));
    assert.notDeepEqual(values.slice(36), values.slice(0, 12));
    await model.dispose();
});

test("TimeDistributed inside TimeDistributed: steps of steps, the names nested", () => {
    const inner = new TimeDistributed({ "layer": new Dense({ "units": 2, "name": "d", "kernelInitializer": new gw.initializers.Ones() }), "name": "inner" });
    const result = passes([2, 3, 4], [new TimeDistributed({ "layer": inner, "name": "outer" })], count(24), [1, 2, 3, 4]);
    assert.deepEqual(result.shape, [1, 2, 3, 2]);
    // A kernel of ones and a bias of zeros: each unit is the sum of a step's features.
    assert.deepEqual(result.training, count(6).flatMap((step) => [0, 1, 2, 3].reduce((sum, feature) => sum + step * 4 + feature, 0)).flatMap((sum) => [sum, sum]));
    assert.deepEqual(Object.keys(result.after).filter((name) => !name.startsWith("optimizer/")).sort(), ["outer/inner/d/bias", "outer/inner/d/kernel"]);
});

test("freezing TimeDistributed freezes its layer, while it holds it", async () => {
    const dense = new Dense({ "units": 2 });
    const wrapper = new TimeDistributed({ "layer": dense, "trainable": false, "name": "frozen" });
    assert.equal(dense.trainable, true);
    const input = new gw.layers.Input({ "shape": [3, 4] });
    const built = buildModel({ "inputs": [input], "outputs": [wrapper.connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    assert.equal(dense.trainable, false);
    assert.equal(built.graph.variables.get(`frozen/${dense.name}/kernel`).trainable, false);
    built.release();
    // Given back, it is its own again.
    assert.equal(dense.trainable, true);
    // A frozen layer stays frozen in a TimeDistributed that trains.
    const own = new Dense({ "units": 2, "trainable": false });
    const holder = new TimeDistributed({ "layer": own, "name": "holder" });
    const second = new gw.layers.Input({ "shape": [3, 4] });
    const again = buildModel({ "inputs": [second], "outputs": [holder.connect(second)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    assert.equal(again.graph.variables.get(`holder/${own.name}/kernel`).trainable, false);
    again.release();
});

test("TimeDistributed refuses a layer that is not its own, and inputs without steps", async () => {
    assert.throws(() => new TimeDistributed({ "layer": {} }), /"layer" must be a layer, such as new gw.layers.Dense/);
    assert.throws(() => new TimeDistributed(), /"layer" must be a layer/);
    const input = new gw.layers.Input({ "shape": [3, 4] });
    const connected = new Dense({ "units": 2 });
    connected.connect(input);
    for (const layer of [connected, input, new Dense({ "units": 2 }).share()]) {
        assert.throws(() => new TimeDistributed({ layer }), /its "layer" must be a layer of its own: not connected, not a model input, and not made by share\(\)/);
    }
    // A layer connected after it was given to a TimeDistributed, in the same model.
    const shared = new Dense({ "units": 4, "name": "twice" });
    const wrapped = new TimeDistributed({ "layer": shared });
    const steps = new gw.layers.Input({ "shape": [3, 4] });
    await assert.rejects(gw.model.create({ "inputs": [steps], "outputs": [shared.connect(wrapped.connect(steps))], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), /holds layer "twice", which must be a layer of its own/);
    // One layer held by two.
    const held = new Dense({ "units": 4 });
    const pair = new gw.layers.Input({ "shape": [3, 4] });
    const twice = new TimeDistributed({ "layer": held }).connect(new TimeDistributed({ "layer": held }).connect(pair));
    await assert.rejects(gw.model.create({ "inputs": [pair], "outputs": [twice], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), new RegExp(`Layer "${held.name}" is already part of a model`));
    await assert.rejects(chain([4], new TimeDistributed({ "layer": new Dense({ "units": 2 }) })), /takes sequences \[batch, steps, \.\.\.\] with at least one dimension after the steps, but got \[batch, 4\]/);
    // A layer of two results.
    class Both extends gw.layers.Layer {
        call([x]) {
            return [x, x];
        }
    }
    await assert.rejects(chain([3, 4], new TimeDistributed({ "layer": new Both({ "name": "both" }) })), /applies a layer of one result, but "both" gives 2/);
});

test("a TimeDistributed model gives its layer back when disposed, and is built again after", async () => {
    const dense = new Dense({ "units": 2 });
    const wrapper = new TimeDistributed({ "layer": dense });
    const input = new gw.layers.Input({ "shape": [3, 4] });
    const output = wrapper.connect(input);
    const make = () => gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const first = await make();
    await assert.rejects(make(), /is already part of another model/);
    await first.dispose();
    const second = await make();
    assert.deepEqual((await predict(second, [count(12), [1, 3, 4]])).shape, [1, 3, 2]);
    await second.dispose();
});

test("a TimeDistributed model trains, saves and loads, and predicts the same", async () => {
    const input = new gw.layers.Input({ "shape": [3, 2, 2, 1] });
    const frames = new TimeDistributed({ "layer": new Conv2D({ "filters": 2, "kernelSize": 2, "activation": "relu" }) }).connect(input);
    const steps = new TimeDistributed({ "layer": new Dense({ "units": 2 }) }).connect(new gw.layers.Reshape({ "targetShape": [3, 2] }).connect(frames));
    const model = await gw.model.create({ "inputs": [input], "outputs": [new Flatten().connect(steps)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }) });
    const dataset = new gw.data.Dataset(async (index) => ({ "x": new gw.data.Tensor(count(12).map((value) => Math.sin(value + index)), [3, 2, 2, 1]), "y": new gw.data.Tensor(count(6).map((value) => value % 2), [6]) }), { "batch": 4 });
    dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
    const history = await model.fit(dataset, { "epochs": 8 });
    assert.ok(history.at(-1).losses.train[0] < history[0].losses.train[0], `loss ${history[0].losses.train[0]} to ${history.at(-1).losses.train[0]}`);
    const loaded = await gw.model.import(await exportBytes(model));
    const probe = [count(24).map((value) => Math.cos(value)), [2, 3, 2, 2, 1]];
    assert.deepEqual(await predict(loaded, probe), await predict(model, probe));
    await Promise.all([model.dispose(), loaded.dispose()]);
});
