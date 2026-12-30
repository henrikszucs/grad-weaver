// Gradients with respect to a model's weights in a Computation (ops.weights(), src/ops/eager/weights.js,
// and ops.gradients() of a record, gradients.js; docs/plans/done/2026-12-30-training-loops-over-models.md),
// on the CPU: the interpreter's, bit for bit, on the graph that the call emits; within 1e-6 of
// central differences in float64, through one training pass and through two; a record of the
// trained weights by getWeights()'s names, masters where kept; and an array beside it.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { JoinedVariables } from "../../../src/core/runtime/variables/joined.js";
import { withGradients } from "../../../src/ops/eager/gradients.js";
import { MODEL_SIDE } from "../../../src/ops/eager/models.js";
import { withModels } from "../../../src/ops/eager/model-ops.js";
import { callRecord } from "../../../src/ops/eager/record.js";
import { assertClose, assertSameValues } from "../../helpers/helpers.js";
import { batchesOf, disposeBatches, modelOf, NETWORKS } from "../../helpers/training-loops.js";

const { Computation } = gw.ops;

// A call that gives fit()'s objective for one training pass on the inputs of a network of `kind`
// and its targets, and its gradients with respect to the model's trained weights: [loss, ...those].
function objectiveCall(model, kind) {
    const count = NETWORKS[kind]("float32").inputs.length;
    return (ops, ...given) => {
        const outputs = ops.predict(model, given.slice(0, count), { "training": true });
        const loss = ops.loss(model, outputs, given.slice(count));
        return [loss, ...Object.values(ops.gradients(loss, ops.weights(model)))];
    };
}

// The interpreter's results of `call` on `given`, on the graph that the call emits, reading the
// model's store as the step does (the variables "0/<name>").
async function interpreted(model, call, given) {
    const side = model[MODEL_SIDE]();
    const graph = new Graph();
    const record = callRecord();
    const ops = withModels(graph, withGradients(graph, createBuilder(graph), record), [side], record);
    const symbols = given.map((tensor, position) => ops.input(`input${position}`, [...tensor.shape], tensor.dtype));
    const fetches = call(ops, ...symbols);
    const read = await side.storeOf("declared");
    try {
        return run(graph, { "feeds": Object.fromEntries(given.map((tensor, position) => [`input${position}`, tensor])), fetches, "variables": new JoinedVariables([["0/", read.store]]) });
    } finally {
        read.dispose();
    }
}

test("the gradients with respect to ops.weights() are the interpreter's, bit for bit, on the graph that the call emits: one read of each weight, several (a layer shared by two inputs, a weight its layer reads three times), batch normalization on the batch's statistics", async () => {
    for (const kind of ["dense", "convolution", "attention", "recurrent", "two", "regularized", "shared"]) {
        const model = await modelOf(kind);
        const [batch] = await batchesOf(model, kind, { "count": 1, "batch": 3 });
        const given = [...batch.x, ...batch.y];
        const call = objectiveCall(model, kind);
        try {
            // The interpreter first: the run writes the moving statistics that it does not read.
            const expected = await interpreted(model, call, given);
            using computation = new Computation({ "models": [model], call });
            const actual = await computation.run(given);
            assert.equal(actual.length, expected.length, kind);
            for (let k = 0; k < expected.length; k++) {
                assertSameValues(await actual[k].data(), await expected[k].data(), `${kind}, result ${k}`);
            }
            [...actual, ...expected].forEach((tensor) => tensor.dispose());
        } finally {
            disposeBatches([batch]);
            await model.dispose();
        }
    }
});

// The gradients of the objective that `call` gives (its first result) with respect to the model's
// trained weights (the rest, in ops.weights()' order) beside central differences in float64, at
// the first `elements` elements of each weight, moved by setWeights().
async function agreesWithDifferences(model, label, call, given, elements = 3) {
    const trainable = new Set(model.summary().layers.flatMap((layer) => layer.weights).filter((weight) => weight.trainable).map((weight) => weight.name));
    using gradients = new Computation({ "models": [model], call });
    using value = new Computation({ "models": [model], "call": (ops, ...inputs) => call(ops, ...inputs)[0] });
    const analytic = await gradients.run(given);
    const all = await model.getWeights();
    // In getWeights()' order, ops.weights()' own.
    const names = Object.keys(all).filter((name) => trainable.has(name));
    const weights = Object.fromEntries(Object.entries(all).filter(([name, tensor]) => trainable.has(name) || tensor.dispose()));
    try {
        assert.equal(analytic.length, names.length + 1, label);
        for (const [position, name] of names.entries()) {
            const values = await weights[name].data();
            const exact = await analytic[position + 1].data();
            assert.equal(analytic[position + 1].dtype, "float64", `${label}: "${name}"`);
            const lossAt = async (element, delta) => {
                const moved = Float64Array.from(values);
                moved[element] += delta;
                await model.setWeights({ [name]: new gw.data.Tensor(moved, [...weights[name].shape], { "dtype": "float64" }) });
                using result = await value.run(given);
                return (await result.data())[0];
            };
            const numeric = [];
            const count = Math.min(elements, values.length);
            for (let element = 0; element < count; element++) {
                numeric.push((await lossAt(element, 1e-6) - await lossAt(element, -1e-6)) / 2e-6);
            }
            await model.setWeights({ [name]: weights[name] });
            assertClose(Array.from(exact.slice(0, count)), numeric, 1e-6);
        }
    } catch (error) {
        error.message = `${label}: ${error.message}`;
        throw error;
    } finally {
        [...analytic, ...Object.values(weights)].forEach((tensor) => tensor.dispose());
    }
}

// (Not the network "regularized": its regularizers' terms and its layer's own are float32 in a model
// of float64, as fit() has them, and a difference of 1e-6 measures their rounding. The interpreter's
// gradients above are its.)
test("within 1e-6 of central differences in float64, for networks of every kind: dense, a convolution with batch normalization, attention, an LSTM, two inputs and two outputs, a shared layer", async () => {
    for (const kind of ["dense", "convolution", "attention", "recurrent", "two", "shared"]) {
        const model = await modelOf(kind, { "dtype": "float64" });
        const [batch] = await batchesOf(model, kind, { "count": 1, "batch": 2, "dtype": "float64" });
        try {
            await agreesWithDifferences(model, kind, objectiveCall(model, kind), [...batch.x, ...batch.y]);
        } finally {
            disposeBatches([batch]);
            await model.dispose();
        }
    }
});

test("through two training passes, as two views of a batch: each pass's gradient added to the weight's", async () => {
    const model = await modelOf("convolution", { "dtype": "float64" });
    const [first, second] = await batchesOf(model, "convolution", { "count": 2, "batch": 2, "dtype": "float64" });
    const call = (ops, a, b, target) => {
        const one = ops.loss(model, ops.predict(model, a, { "training": true }), [target]);
        const two = ops.loss(model, ops.predict(model, b, { "training": true }), [target]);
        const loss = ops.add(one, ops.mul(two, ops.constant(0.5, [], "float32")));
        return [loss, ...Object.values(ops.gradients(loss, ops.weights(model)))];
    };
    try {
        await agreesWithDifferences(model, "two passes", call, [first.x[0], second.x[0], first.y[0]]);
    } finally {
        disposeBatches([first, second]);
        await model.dispose();
    }
});

test("a record gives a record of the trained weights by getWeights()'s names, masters and their dtype where kept; an array the same values in order, zeros where the target does not reach", async () => {
    const model = await modelOf("two", { "compile": { "precision": "bfloat16" } });
    const [batch] = await batchesOf(model, "two", { "count": 1, "batch": 3 });
    const layers = model.summary().layers;
    const trainable = new Set(layers.flatMap((layer) => layer.weights).filter((weight) => weight.trainable).map((weight) => weight.name));
    const weights = await model.getWeights();
    const trained = Object.keys(weights).filter((name) => trainable.has(name));
    Object.values(weights).forEach((tensor) => tensor.dispose());
    // The layer of the second output, which a loss of the first does not reach.
    const last = layers.find((layer) => layer.type === "dense" && layer.outputShapes[0].at(-1) === 1).weights.map((weight) => weight.name);
    try {
        // One output only: the last Dense's weights are not reached.
        const objective = (ops, given) => ops.reduceSum(ops.square(ops.predict(model, given, { "training": true })[0]));
        let names = null;
        let reached = null;
        using byRecord = new Computation({
            "models": [model],
            "call": (ops, ...given) => {
                const weights = ops.weights(model);
                names = Object.keys(weights);
                const gradients = ops.gradients(objective(ops, given), weights);
                reached = Object.keys(gradients);
                return Object.values(gradients);
            }
        });
        using byArray = new Computation({ "models": [model], "call": (ops, ...given) => ops.gradients(objective(ops, given), Object.values(ops.weights(model))) });
        const records = await byRecord.run(batch.x);
        const arrays = await byArray.run(batch.x);
        assert.deepEqual(names, trained);
        assert.deepEqual(reached, trained.filter((name) => !last.includes(name)));
        assert.equal(arrays.length, trained.length);
        for (const [position, name] of trained.entries()) {
            assert.equal(arrays[position].dtype, "float32", `"${name}": the master's dtype`);
            const values = await arrays[position].data();
            const at = reached.indexOf(name);
            if (at === -1) {
                assert.ok(values.every((value) => value === 0), `"${name}" is not reached: zeros`);
            } else {
                assertSameValues(values, await records[at].data(), `"${name}"`);
            }
        }
        [...records, ...arrays].forEach((tensor) => tensor.dispose());
    } finally {
        disposeBatches([batch]);
        await model.dispose();
    }
});
