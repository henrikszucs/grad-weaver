// What a training loop over a model refuses (src/ops/eager/predict.js, loss.js, update.js,
// model/computation-training.js; docs/plans/done/2026-12-30-training-loops-over-models.md), each with
// a message that says what to do: ops.weights(), ops.loss() and ops.update() outside a
// Computation's call(); a training pass of master weights; ops.loss() of values that are not a
// training pass's, and of wrong targets; ops.update() of a model it cannot update yet, twice, of
// names that are not trained weights, of gradients of the wrong shape or dtype.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { twoNetworks } from "../../helpers/phased-models.js";
import { batchesOf, disposeBatches, modelOf, NETWORKS } from "../../helpers/training-loops.js";

const { Computation } = gw.ops;

// Asserts that a run of a Computation of `models` whose call() is `call` rejects with `pattern`.
async function refuses(models, call, inputs, pattern) {
    using computation = new Computation({ models, call });
    await assert.rejects(computation.run(inputs), pattern);
}

test("ops.weights(), ops.loss() and ops.update() are a Computation's alone: refused in a layer, as eager ops, and as names of ops of one's own", async () => {
    using x = new gw.data.Tensor([1, 2], [1, 2]);
    for (const name of ["weights", "loss", "update"]) {
        class Using extends gw.layers.Layer {
            call([input], ops) {
                ops[name](null, input);
                return input;
            }
        }
        const input = new gw.layers.Input({ "shape": [2] });
        await assert.rejects(gw.model.create({ "inputs": [input], "outputs": [new Using().connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() }), new RegExp(`ops\\.${name}\\(\\) .* in a Computation's call\\(\\)`));
        await assert.rejects(gw.ops.eager[name](x), new RegExp(`gw\\.ops\\.eager\\.${name}\\(\\) is not an eager op`));
        assert.throws(() => gw.ops.define({ name, "inputs": ["x"], "shape": ([shape]) => shape, "dtype": ([dtype]) => dtype, "reference": () => {} }), new RegExp(`"${name}" cannot name an op`));
    }
});

test("a training pass: \"training\" true or false, of the declared weights", async () => {
    const model = await modelOf("dense", { "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01, "ema": { "decay": 0.9 } }) });
    const [batch] = await batchesOf(model, "dense", { "count": 1, "batch": 2 });
    try {
        await refuses([model], (ops, x) => ops.predict(model, x, { "training": 1 }), batch.x, /"training" of ops.predict\(\) must be true or false/);
        await refuses([model], (ops, x) => ops.predict(model, x, { "training": true, "weights": "average" }), batch.x, /the training pass calculates with the declared weights, as fit\(\) does/);
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});

test("ops.loss(): the outputs of a training pass of the model in the call, targets of the losses' shapes and dtypes, sample weights where the model takes them; not of a model in phases", async () => {
    const model = await modelOf("two");
    const [batch] = await batchesOf(model, "two", { "count": 1, "batch": 2 });
    const [x, y] = [batch.x, batch.y];
    const trained = (ops, a, b) => ops.predict(model, [a, b], { "training": true });
    try {
        await refuses([model], (ops, a, b, c, d) => ops.loss(model, ops.predict(model, [a, b]), [c, d]), [...x, ...y], /takes the outputs of a training pass of the model in this call/);
        await refuses([model], (ops, a, b, c, d) => ops.loss(model, [trained(ops, a, b)[0]], [c, d]), [...x, ...y], /takes the outputs of a training pass of the model in this call/);
        await refuses([model], (ops, a, b, c) => ops.loss(model, trained(ops, a, b), [c]), [...x, ...y], /the model's losses take 2 target\(s\), one per output, as an array, but got an array of 1/);
        await refuses([model], (ops, a, b, c, d) => ops.loss(model, trained(ops, a, b), [d, c]), [...x, ...y], /target 0 must have shape \[2, 2\] \(the pass's batch, then the target's shape\), but has \[2, 1\]/);
        await refuses([model], (ops, a, b, c, d) => ops.loss(model, trained(ops, a, b), [ops.cast(c, "float64"), d]), [...x, ...y], /target 0 must be "float32", as the loss takes it, but is "float64"/);
        await refuses([model], (ops, a, b, c, d) => ops.loss(model, trained(ops, a, b), [c, d], { "sampleWeight": ops.reduceSum(c, [1]) }), [...x, ...y], /this model takes no sample weights: create it with "sampleWeights": true/);
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
    const network = NETWORKS.dense("float32");
    const predicting = await gw.model.create({ "inputs": network.inputs, "outputs": network.outputs });
    const weighted = await modelOf("dense", { "sampleWeights": true });
    const [one] = await batchesOf(weighted, "dense", { "count": 1, "batch": 2 });
    try {
        await refuses([predicting], (ops, a, b) => ops.loss(predicting, ops.predict(predicting, a, { "training": true }), [b]), [...one.x, ...one.y], /this model has no losses, so it takes no targets/);
        await refuses([weighted], (ops, a, b) => ops.loss(weighted, ops.predict(weighted, a, { "training": true }), [b], { "sampleWeight": b }), [...one.x, ...one.y], /"sampleWeight" must be a value of the call of shape \[2\] \(the pass's batch\) and dtype "float32"/);
    } finally {
        disposeBatches([one]);
        await Promise.all([predicting.dispose(), weighted.dispose()]);
    }
    const phased = await gw.model.create(twoNetworks());
    using inputs = new gw.data.Tensor([1, 2, 3, 4, 5, 6], [2, 3]);
    using wanted = new gw.data.Tensor([1, 2, 3, 4], [2, 2]);
    try {
        await refuses([phased], (ops, a, b) => ops.loss(phased, ops.predict(phased, [a, b], { "training": true }), [b, b]), [inputs, wanted], /ops.loss\(\): this model trains in phases, whose objectives are each phase's own: fit\(\) trains it/);
    } finally {
        await phased.dispose();
    }
});

test("ops.update(): a record of gradients of trained weights, of their shapes and of a float dtype, once a call", async () => {
    const model = await modelOf("dense");
    const [batch] = await batchesOf(model, "dense", { "count": 1, "batch": 2 });
    const update = (gradients) => (ops, x, y) => {
        const loss = ops.loss(model, ops.predict(model, x, { "training": true }), [y]);
        ops.update(model, gradients(ops, ops.gradients(loss, ops.weights(model)), loss));
        return [loss];
    };
    const given = [...batch.x, ...batch.y];
    try {
        await refuses([model], update((ops, gradients) => Object.values(gradients)), given, /takes the gradients as a record, a weight's name -> its gradient, .* but got an array/);
        await refuses([model], update((ops, gradients, loss) => loss), given, /takes the gradients as a record/);
        await refuses([model], update((ops, gradients) => ({ ...gradients, "dense_0/kernel": Object.values(gradients)[0] })), given, /"dense_0\/kernel" is not a weight that this model's optimizer trains. Its trained weights: "/);
        await refuses([model], update((ops, gradients) => {
            const [name] = Object.keys(gradients);
            return { [name]: ops.reshape(gradients[name], [gradients[name].shape[1], gradients[name].shape[0]]) };
        }), given, /the gradient of ".+" has shape \[8, 6\], but the weight \[6, 8\]/);
        await refuses([model], update((ops, gradients) => {
            const [name] = Object.keys(gradients);
            return { [name]: ops.cast(gradients[name], "int32") };
        }), given, /has dtype "int32", but a gradient is of a float dtype/);
        await refuses([model], update((ops, gradients) => ({ [Object.keys(gradients)[0]]: 1 })), given, /is a number, but it must be a value of this call/);
        await refuses([model], (ops, x, y) => {
            const loss = ops.loss(model, ops.predict(model, x, { "training": true }), [y]);
            const gradients = ops.gradients(loss, ops.weights(model));
            ops.update(model, gradients);
            ops.update(model, gradients);
            return [loss];
        }, given, /updates a model once in a call: add the gradients up before, ops.add\(\)/);
        await refuses([model], () => [], given, /must give a value made with the op builder it was given, or a non-empty array of them \(empty where it updates a model\)/);
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});

test("ops.update() of a model it cannot update yet: without an optimizer, in phases, accumulating, scaling its loss, on several resources", async () => {
    const phased = await gw.model.create(twoNetworks());
    using x3 = new gw.data.Tensor([1, 2, 3, 4, 5, 6], [2, 3]);
    using wanted = new gw.data.Tensor([1, 2, 3, 4], [2, 2]);
    try {
        await refuses([phased], (ops, a, b) => {
            const outputs = ops.predict(phased, [a, b], { "training": true });
            const loss = ops.reduceSum(ops.square(outputs[0]));
            ops.update(phased, ops.gradients(loss, ops.weights(phased)));
            return [loss];
        }, [x3, wanted], /this model trains in phases, each with an optimizer of its own, which a loop of one's own does not update yet: fit\(\) trains it/);
    } finally {
        await phased.dispose();
    }
    const network = () => NETWORKS.dense("float32");
    const create = (options) => {
        const { inputs, outputs } = network();
        return gw.model.create({ inputs, outputs, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD(), ...options });
    };
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const plain = network();
    const models = [
        [await gw.model.create({ "inputs": plain.inputs, "outputs": plain.outputs }), /this model has no optimizer. Create it with one, or import it with one/],
        [await create({ "optimizer": new gw.optimizers.SGD({ "accumulationSteps": 2 }) }), /its optimizer adds the gradients of 2 batches up before an update \("accumulationSteps"\)/],
        [await create({ "compile": { "precision": "float16" } }), /its optimizer scales the loss \("lossScale"/],
        [await create({ "resources": ids }), /this model runs on 2 resources/]
    ];
    using x = new gw.data.Tensor(Array.from({ "length": 12 }, (_, k) => k / 12), [2, 6]);
    try {
        for (const [model, pattern] of models) {
            await refuses([model], (ops, input) => {
                const outputs = ops.predict(model, [input], { "training": true });
                const loss = ops.reduceSum(ops.square(outputs[0]));
                ops.update(model, ops.gradients(loss, ops.weights(model)));
                return [loss];
            }, [x], pattern);
        }
    } finally {
        await Promise.all(models.map(([model]) => model.dispose()));
        for (const id of ids) {
            await gw.backend.removeResource(id);
        }
    }
});
