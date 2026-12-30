// How the runs of a training loop over a model go (src/ops/eager/computation.js, step.js, model-ops.js;
// model/computation-side.js, computation-training.js; docs/plans/done/2026-12-30-training-loops-over-models.md),
// on the CPU: the weights left out of an update and a frozen layer's keep their values and state;
// two training passes in a call, and a training pass beside a prediction; writes that land when
// the run ends; the count of training steps; a run's turn in the model's queue, and in a callback
// of fit(); the work kept on the weights done again after an update.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { batchesOf, disposeBatches, fitOn, loopOf, loopOn, modelOf, trainingState, twins } from "../../helpers/training-loops.js";

const { Computation } = gw.ops;
const { layers } = gw;

// The values of tensors, freed: typed arrays.
async function valuesOf(tensors) {
    const values = await Promise.all(tensors.map((tensor) => tensor.data()));
    tensors.forEach((tensor) => tensor.dispose());
    return values;
}

// One batch of the network "dense" as a dataset of 3 samples (inputs [6], targets [3]).
async function datasetOf({ x, y }) {
    const [inputs, targets] = [await x[0].data(), await y[0].data()];
    const dataset = new gw.data.Dataset(async (k) => ({ "x": new gw.data.Tensor(inputs.slice(k * 6, k * 6 + 6), [6]), "y": new gw.data.Tensor(targets.slice(k * 3, k * 3 + 3), [3]) }), { "batch": 3 });
    dataset.add(0, 1, 2);
    return dataset;
}

test("the weights left out of ops.update() keep their values and their optimizer's state, weight decay too; the optimizer's count counts each update, and a call that only writes gives nothing", async () => {
    const model = await modelOf("dense", { "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01, "weightDecay": 0.1 }) });
    const [batch] = await batchesOf(model, "dense", { "count": 1, "batch": 3 });
    const before = await trainingState(model);
    let last = null;
    using loop = new Computation({
        "models": [model],
        "call": (ops, x, y) => {
            const loss = ops.loss(model, ops.predict(model, x, { "training": true }), [y]);
            const gradients = ops.gradients(loss, ops.weights(model));
            // The weights of the last layer alone.
            last = Object.keys(gradients).slice(-2);
            ops.update(model, Object.fromEntries(last.map((name) => [name, gradients[name]])));
            return [];
        }
    });
    try {
        assert.deepEqual(await loop.run([...batch.x, ...batch.y]), []);
        assert.deepEqual(await loop.run([...batch.x, ...batch.y]), []);
        const after = await trainingState(model);
        assert.equal(after.step, 2);
        assert.deepEqual(Array.from(after.variables["optimizer/step"]), [2]);
        for (const [name, values] of Object.entries(before.variables)) {
            if (last.some((weight) => name === weight || name.startsWith(`optimizer/${weight}/`))) {
                assert.notDeepEqual(after.variables[name], values, `"${name}" is updated`);
            } else if (name !== "optimizer/step") {
                assertSameValues(after.variables[name], values, `"${name}" is as it was`);
            }
        }
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});

test("a frozen layer's weights are not among ops.weights(), ops.update() refuses a gradient of one, and a loop leaves them as fit() does", async () => {
    const input = new layers.Input({ "shape": [6] });
    const frozen = new layers.Dense({ "units": 5, "activation": "tanh", "trainable": false });
    const output = new layers.Dense({ "units": 3 }).connect(frozen.connect(input));
    const made = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
    const { fitted, looped } = await twins(made);
    const batches = await batchesOf(fitted, "dense", { "count": 2, "batch": 3 });
    const kernel = `${frozen.name}/kernel`;
    try {
        const start = (await trainingState(looped)).variables[kernel];
        let names = null;
        using reading = new Computation({ "models": [looped], "call": (ops, x) => {
            names = Object.keys(ops.weights(looped));
            return ops.predict(looped, x);
        } });
        (await reading.run(batches[0].x)).dispose();
        assert.ok(!names.includes(kernel) && names.length === 2, names.join(", "));
        using refused = new Computation({ "models": [looped], "call": (ops, x) => {
            ops.update(looped, { [kernel]: ops.broadcastTo(ops.constant(0, [], "float32"), [6, 5]) });
            return ops.predict(looped, x);
        } });
        await assert.rejects(refused.run(batches[0].x), new RegExp(`"${kernel}" is not a weight that this model's optimizer trains`));
        await fitOn(fitted, batches);
        await loopOn(looped, batches);
        const [a, b] = [await trainingState(fitted), await trainingState(looped)];
        assertSameValues(b.variables[kernel], start, "the frozen kernel");
        for (const [name, values] of Object.entries(a.variables)) {
            assertSameValues(b.variables[name], values, `"${name}"`);
        }
    } finally {
        disposeBatches(batches);
        await Promise.all([fitted.dispose(), looped.dispose()]);
    }
});

test("two training passes in a call: the second's batch normalization reads what the first assigned, as two runs one after the other leave it; each draws dropout masks of its own; a prediction beside them is predict()'s", async () => {
    const { "fitted": chained, "looped": apart } = await twins(await modelOf("convolution"));
    const [first, second] = await batchesOf(chained, "convolution", { "count": 2, "batch": 3 });
    try {
        using both = new Computation({ "models": [chained], "call": (ops, a, b) => [ops.predict(chained, a, { "training": true }), ops.predict(chained, b, { "training": true }), ops.predict(chained, a)] });
        using one = new Computation({ "models": [apart], "call": (ops, a) => ops.predict(apart, a, { "training": true }) });
        const predicted = await valuesOf(await chained.predict(first.x));
        const [a, b, inference] = await valuesOf(await both.run([first.x[0], second.x[0]]));
        const [c, d] = await valuesOf([await one.run(first.x), await one.run(second.x)]);
        assertSameValues(a, c, "the first pass");
        assertSameValues(b, d, "the second pass");
        assertSameValues(inference, predicted[0], "the prediction beside them, with the statistics of before the run");
        const [x, y] = [await trainingState(chained), await trainingState(apart)];
        assert.equal(x.step, 0, "training passes alone count no step");
        for (const [name, values] of Object.entries(y.variables)) {
            assertSameValues(x.variables[name], values, `"${name}"`);
        }
    } finally {
        disposeBatches([first, second]);
        await Promise.all([chained.dispose(), apart.dispose()]);
    }
    const model = await modelOf("dropout");
    const [batch] = await batchesOf(model, "dropout", { "count": 1, "batch": 4 });
    try {
        using views = new Computation({ "models": [model], "call": (ops, x) => [ops.predict(model, x, { "training": true }), ops.predict(model, x, { "training": true })] });
        const [a, b] = await valuesOf(await views.run(batch.x));
        assert.notDeepEqual(a, b, "two masks");
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});

test("writes land when the run ends: an ops.predict() after ops.update() in the call reads the weights from before the run, and the next run reads the new", async () => {
    const model = await modelOf("dense");
    const [batch] = await batchesOf(model, "dense", { "count": 1, "batch": 3 });
    using loop = new Computation({
        "models": [model],
        "call": (ops, x, y) => {
            const loss = ops.loss(model, ops.predict(model, x, { "training": true }), [y]);
            ops.update(model, ops.gradients(loss, ops.weights(model)));
            return ops.predict(model, x);
        }
    });
    try {
        const [before] = await valuesOf(await model.predict(batch.x));
        const [during] = await valuesOf([await loop.run([...batch.x, ...batch.y])]);
        const [after] = await valuesOf(await model.predict(batch.x));
        assertSameValues(during, before, "the run's prediction");
        assert.notDeepEqual(after, before, "the weights are updated");
        const [next] = await valuesOf([await loop.run([...batch.x, ...batch.y])]);
        assertSameValues(next, after, "the next run's prediction");
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});

test("a run that updates a model counts one of its training steps, and one that fails is taken back", async () => {
    const model = await modelOf("dense");
    const [first, second] = await batchesOf(model, "dense", { "count": 2, "batch": 3 });
    using loop = loopOf(model, 1);
    try {
        await valuesOf(await loop.run([...first.x, ...first.y]));
        assert.equal((await trainingState(model)).step, 1);
        // A run that waits for fit(), its input freed meanwhile: it fails as it runs.
        const fitting = fitOn(model, [first]);
        const failing = assert.rejects(loop.run([...second.x, ...second.y]), /disposed/);
        second.x[0].dispose();
        await fitting;
        await failing;
        assert.equal((await trainingState(model)).step, 2);
    } finally {
        disposeBatches([first, second]);
        await model.dispose();
    }
});

test("a run that updates takes its turn alone: after the calls made before it, fit()'s too, before those made after; in a callback of fit(), at once", async () => {
    const model = await modelOf("dense");
    const [batch] = await batchesOf(model, "dense", { "count": 1, "batch": 3 });
    using loop = loopOf(model, 1);
    try {
        const order = [];
        await Promise.all([
            model.fit(await datasetOf(batch), { "epochs": 2 }).then(() => order.push("fit")),
            loop.run([...batch.x, ...batch.y]).then(async (results) => order.push("loop", ...await valuesOf(results))),
            model.predict(batch.x).then(async (results) => order.push("predict", ...await valuesOf(results)))
        ]);
        assert.deepEqual(order.filter((each) => typeof each === "string"), ["fit", "loop", "predict"]);
        assert.equal((await trainingState(model)).step, 3);
        let inside = 0;
        await model.fit(await datasetOf(batch), {
            "epochs": 2,
            "callbacks": { "onEpochEnd": async () => {
                await valuesOf(await loop.run([...batch.x, ...batch.y]));
                inside++;
            } }
        });
        assert.equal(inside, 2);
        assert.equal((await trainingState(model)).step, 7);
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});

test("the work kept on the weights runs again after a loop's update: predict() and ops.predict() of a model in bfloat16 give what a copy that has not run gives", async () => {
    const compile = { "precision": "bfloat16" };
    const { fitted, looped } = await twins(await modelOf("convolution", { compile }), { compile });
    const batches = await batchesOf(fitted, "convolution", { "count": 2, "batch": 3 });
    using reading = new Computation({ "models": [looped], "call": (ops, x) => ops.predict(looped, x) });
    try {
        // What looped keeps of its weights, made before the update.
        await valuesOf(await looped.predict(batches[0].x));
        await valuesOf([await reading.run(batches[0].x)]);
        await fitOn(fitted, batches);
        await loopOn(looped, batches);
        const [expected] = await valuesOf(await fitted.predict(batches[0].x));
        const [actual] = await valuesOf(await looped.predict(batches[0].x));
        const [computed] = await valuesOf([await reading.run(batches[0].x)]);
        assertSameValues(actual, expected, "predict()");
        assertSameValues(computed, expected, "ops.predict()");
    } finally {
        disposeBatches(batches);
        await Promise.all([fitted.dispose(), looped.dispose()]);
    }
});
