// A layer on several paths (share()) whose state a training step updates: a BatchNormalization
// that trains normalizes each path with the statistics of its own batch and updates its averages
// once per path, in the order the paths were connected, the second from the first's result (as a
// PyTorch module called twice in a step); gamma and beta are trained by both paths' gradients. The
// step against the formulas in float64 and against the interpreter; and the same rule for any
// layer that assigns a variable in its training pass.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { EPSILON, LEFT, moved, RATE, RIGHT, statistics, stepByHand, TARGETS, twoPathDataset, twoPaths, weightsOf } from "../../helpers/shared-norm-models.js";

const device = await CPU.module.createDevice({ "resource": "test-device" });

// The feeds of twoPaths()'s training step, as compareWithInterpreter() takes them.
const feedsOf = (built) => ({
    [built.inputNames[0]]: [LEFT, [4, 2]],
    [built.inputNames[1]]: [RIGHT, [4, 2]],
    [built.targetNames[0]]: [TARGETS, [4, 2]],
    "optimizer:learningRate": [[RATE], [], "float64"]
});

// The variables after `steps` training steps of a built model in the interpreter, by name.
function trainedInInterpreter(built, steps = 1) {
    const feeds = Object.fromEntries(Object.entries(feedsOf(built)).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
    const store = new VariableStore(built.graph);
    for (let step = 0; step < steps; step++) {
        run(built.graph, { feeds, "fetches": built.train.fetches, "variables": store, "assign": built.train.assigns }).forEach((tensor) => tensor.dispose());
    }
    Object.values(feeds).forEach((tensor) => tensor.dispose());
    return Object.fromEntries([...built.graph.variables.keys()].map((name) => [name, Array.from(store.get(name).data)]));
}

function assertStep(actual, expected, label) {
    for (const name of ["movingMean", "movingVariance", "gamma", "beta"]) {
        assertClose(actual[`norm/${name}`], expected[name], 1e-6);
        assert.notDeepEqual(actual[`norm/${name}`], name === "movingVariance" || name === "gamma" ? [1, 1] : [0, 0], `${label}: ${name} changed`);
    }
}

test("a shared BatchNormalization trains: each path its own statistics, the averages updated once per path, gamma and beta by both", async () => {
    const built = buildModel(twoPaths());
    // One assignment per variable: the two updates of each average are one chain.
    const assigned = built.train.assigns.map((node) => node.attrs.variable);
    assert.equal(new Set(assigned).size, assigned.length);
    assert.deepEqual(built.parts.trainingAssigns.map((node) => node.attrs.variable), ["norm/movingMean", "norm/movingVariance"]);
    assertStep(trainedInInterpreter(built), stepByHand(), "the interpreter");
    // The compiled step and the interpreter agree bit for bit, over two steps.
    compareWithInterpreter(built.graph, built.train, feedsOf(built), { "backend": CPU.name, device });
    built.release();

    // The same through fit(), and the averages are what predict() normalizes with, unchanged by it.
    const model = await gw.model.create(twoPaths());
    await model.fit(twoPathDataset(), { "epochs": 1 });
    const after = await weightsOf(model);
    assertStep(after, stepByHand(), "fit()");
    const inputs = [new gw.data.Tensor(LEFT, [4, 2]), new gw.data.Tensor(RIGHT, [4, 2])];
    const [predicted] = [await model.predict(inputs)].flat();
    const expected = LEFT.map((value, index) => {
        const feature = index % 2;
        const normalized = (x) => (x - after["norm/movingMean"][feature]) / Math.sqrt(after["norm/movingVariance"][feature] + EPSILON) * after["norm/gamma"][feature] + after["norm/beta"][feature];
        return normalized(value) + normalized(RIGHT[index]);
    });
    assertClose(Array.from(await predicted.data()), expected, 1e-5);
    await model.evaluate(twoPathDataset());
    assert.deepEqual(await weightsOf(model), after, "predict() and evaluate() leave the averages");
    [...inputs, predicted].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

test("the paths' updates come in the order the paths were connected, whichever the model reaches first", () => {
    const left = statistics(LEFT);
    const right = statistics(RIGHT);
    for (const first of ["norm", "twin"]) {
        for (const flipped of [false, true]) {
            const built = buildModel(twoPaths({ first, flipped }));
            const after = trainedInInterpreter(built);
            const order = first === "norm" ? [left, right] : [right, left];
            const label = `${first} connected first${flipped ? ", the twin reached first" : ""}`;
            assertClose(after["norm/movingMean"], moved(moved([0, 0], order[0].mean), order[1].mean), 1e-6);
            assertClose(after["norm/movingVariance"], moved(moved([1, 1], order[0].variance), order[1].variance), 1e-6);
            // The other order gives other averages (the paths' statistics differ).
            const other = moved(moved([0, 0], order[1].mean), order[0].mean);
            assert.ok(Math.abs(after["norm/movingMean"][0] - other[0]) > 1e-3, label);
            compareWithInterpreter(built.graph, built.train, feedsOf(built), { "backend": CPU.name, device });
            built.release();
        }
    }
    // A second step starts from the first's averages.
    const built = buildModel(twoPaths({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0 }) }));
    const once = stepByHand();
    const twice = stepByHand({ "mean": once.movingMean, "variance": once.movingVariance });
    const after = trainedInInterpreter(built, 2);
    assertClose(after["norm/movingMean"], twice.movingMean, 1e-6);
    assertClose(after["norm/movingVariance"], twice.movingVariance, 1e-6);
    built.release();
});

test("a frozen shared BatchNormalization normalizes with its averages and never updates them", async () => {
    const built = buildModel(twoPaths({ "layer": { "trainable": false } }));
    assert.deepEqual(built.parts.trainingAssigns, []);
    built.release();
    // Three paths: three updates in order.
    const inputs = [LEFT, RIGHT, TARGETS].map(() => new gw.layers.Input({ "shape": [2] }));
    const norm = new gw.layers.BatchNormalization({ "name": "norm", "momentum": 0.5 });
    const nodes = [norm.connect(inputs[0]), norm.share().connect(inputs[1]), norm.share().connect(inputs[2])];
    const model = await gw.model.create({ inputs, "outputs": [new gw.layers.Add().connect(...nodes)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const cut = (values, index) => new gw.data.Tensor(values.slice(index * 2, index * 2 + 2), [2]);
    const dataset = new gw.data.Dataset(async (index) => ({ "x": [cut(LEFT, index), cut(RIGHT, index), cut(TARGETS, index)], "y": cut(TARGETS, index) }), { "batch": 4 });
    dataset.add(0, 1, 2, 3);
    await model.fit(dataset, { "epochs": 1 });
    const expected = [LEFT, RIGHT, TARGETS].reduce((average, values) => moved(average, statistics(values).mean, 0.5), [0, 0]);
    assertClose((await weightsOf(model))["norm/movingMean"], expected, 1e-6);
    await model.dispose();
});

// Any layer's state follows the rule, through the model and not the layer: a count that each path
// adds to, and a state that keeps the last path's value without reading its own.
class Counting extends gw.layers.Layer {
    build() {
        this.count = this.addVariable("count", [], { "trainable": false });
        this.last = this.addVariable("last", [], { "trainable": false });
    }

    call([x], ops, context) {
        if (context.training) {
            ops.assign(this.count, ops.add(ops.mul(ops.read(this.count), 2), 1));
            ops.assign(this.last, ops.reduceMax(x));
        }
        return x;
    }
}

test("a custom layer's state on several paths is updated path after path too", () => {
    for (const first of ["counting", "twin"]) {
        const left = new gw.layers.Input({ "shape": [2] });
        const right = new gw.layers.Input({ "shape": [2] });
        const counting = new Counting({ "name": "counting" });
        const twin = counting.share({ "name": "twin" });
        const connect = { "counting": () => counting.connect(left), "twin": () => twin.connect(right) };
        connect[first]();
        connect[first === "counting" ? "twin" : "counting"]();
        const dense = new gw.layers.Dense({ "units": 2 }).connect(new gw.layers.Add().connect(counting, twin));
        const built = buildModel({ "inputs": [left, right], "outputs": [dense], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        const after = trainedInInterpreter(built, 2);
        // 2 * count + 1, twice a step: 0, 1, 3, then 7, 15.
        assert.deepEqual(after["counting/count"], [15]);
        // The largest value of the path connected last.
        assert.deepEqual(after["counting/last"], [Math.max(...(first === "counting" ? RIGHT : LEFT))]);
        compareWithInterpreter(built.graph, built.train, feedsOf(built), { "backend": CPU.name, device });
        built.release();
    }
});
