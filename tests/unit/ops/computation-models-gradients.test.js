// Gradients through ops.predict() (src/ops/eager/predict.js, model-ops.js) with respect to a model's inputs, on
// the CPU: the interpreter's, bit for bit, on the graph that the call emits; within 1e-6 of central
// differences in float64, for models of float64 layers of every kind; second derivatives, a
// gradient penalty's; and an input moved along its gradient, as an adversarial example is made.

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
import { inputsOf, KINDS, trainedModel } from "../../helpers/computation-models.js";
import { assertClose, assertSameValues } from "../../helpers/helpers.js";

const { Computation } = gw.ops;

// The sum of sin() of every output of `model` on the call's values: a loss that reads them all.
function lossOf(ops, model, given) {
    const outputs = ops.predict(model, given);
    return outputs.map((output) => ops.reduceSum(ops.sin(output))).reduce((sum, each) => ops.add(sum, each));
}

test("the gradients through a model are the interpreter's, bit for bit, on the graph that the call emits", async () => {
    for (const kind of ["dense", "convolution", "attention"]) {
        const model = await trainedModel(kind);
        const inputs = inputsOf(kind, 3, 40);
        const call = (ops, ...given) => [lossOf(ops, model, given), ...ops.gradients(lossOf(ops, model, given), given)];
        // The interpreter, on the graph the call emits, reading the model's store as the step does.
        const side = model[MODEL_SIDE]();
        const graph = new Graph();
        const record = callRecord();
        const ops = withModels(graph, withGradients(graph, createBuilder(graph), record), [side], record);
        const symbols = inputs.map((tensor, position) => ops.input(`input${position}`, [...tensor.shape], tensor.dtype));
        const read = await side.storeOf("declared");
        const expected = run(graph, { "feeds": Object.fromEntries(inputs.map((tensor, position) => [`input${position}`, tensor])), "fetches": call(ops, ...symbols), "variables": new JoinedVariables([["0/", read.store]]) });
        using computation = new Computation({ "models": [model], call });
        const actual = await computation.run(inputs);
        try {
            for (let k = 0; k < expected.length; k++) {
                assertSameValues(await actual[k].data(), await expected[k].data(), `${kind}, result ${k}`);
            }
        } finally {
            [...actual, ...expected, ...inputs].forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
    }
});

// The gradients of lossOf() by ops.gradients beside central differences, for every element of every
// input, of a model of `kind` in float64.
async function agreesWithDifferences(kind) {
    const model = await trainedModel(kind, { "dtype": "float64" });
    const inputs = inputsOf(kind, 2, 41, "float64");
    const value = new Computation({ "models": [model], "call": (ops, ...given) => lossOf(ops, model, given) });
    const gradients = new Computation({ "models": [model], "call": (ops, ...given) => ops.gradients(lossOf(ops, model, given), given) });
    const lossAt = async (k, element, delta) => {
        const values = Float64Array.from(await inputs[k].data());
        values[element] += delta;
        using moved = new gw.data.Tensor(values, [...inputs[k].shape], { "dtype": "float64" });
        using result = await value.run(inputs.map((tensor, j) => (j === k ? moved : tensor)));
        return (await result.data())[0];
    };
    try {
        const analytic = await gradients.run(inputs);
        for (let k = 0; k < inputs.length; k++) {
            const numeric = [];
            for (let element = 0; element < inputs[k].shape.reduce((product, dimension) => product * dimension, 1); element++) {
                numeric.push((await lossAt(k, element, 1e-6) - await lossAt(k, element, -1e-6)) / 2e-6);
            }
            assert.equal(analytic[k].dtype, "float64", kind);
            assertClose(await analytic[k].data(), numeric, 1e-6);
        }
        analytic.forEach((tensor) => tensor.dispose());
    } catch (error) {
        error.message = `${kind}: ${error.message}`;
        throw error;
    } finally {
        [...inputs, value, gradients].forEach((item) => item.dispose());
        await model.dispose();
    }
}

test("the gradients through a model agree with central differences in float64: dense layers, a convolution with batch normalization and pooling, attention, an LSTM, two inputs", async () => {
    for (const kind of Object.keys(KINDS)) {
        await agreesWithDifferences(kind);
    }
});

test("second derivatives through a model: a gradient penalty's gradient, beside central differences of the penalty", async () => {
    const model = await trainedModel("dense", { "dtype": "float64" });
    // The squared norm of the gradient of the model's output's sum with respect to its input.
    const penalty = (ops, x) => ops.reduceSum(ops.square(ops.gradients(ops.reduceSum(ops.predict(model, x)), [x])[0]));
    using value = new Computation({ "models": [model], "call": penalty });
    using gradient = new Computation({ "models": [model], "call": (ops, x) => ops.gradients(penalty(ops, x), [x])[0] });
    using x = inputsOf("dense", 2, 42, "float64")[0];
    try {
        using analytic = await gradient.run([x]);
        const at = async (element, delta) => {
            const values = Float64Array.from(await x.data());
            values[element] += delta;
            using moved = new gw.data.Tensor(values, [...x.shape], { "dtype": "float64" });
            using result = await value.run([moved]);
            return (await result.data())[0];
        };
        const numeric = [];
        for (let element = 0; element < 12; element++) {
            numeric.push((await at(element, 1e-6) - await at(element, -1e-6)) / 2e-6);
        }
        assert.ok(numeric.some((each) => Math.abs(each) > 1e-3), "the penalty depends on the input");
        assertClose(await analytic.data(), numeric, 1e-6);
    } finally {
        await model.dispose();
    }
});

test("an input moved along the sign of its loss's gradient (FGSM) raises the loss, and a saliency map is the gradient's size", async () => {
    const model = await trainedModel("convolution");
    try {
        using x = inputsOf("convolution", 4, 43)[0];
        using target = new gw.data.Tensor([0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0], [4, 3]);
        const lossOf = (ops, x, target) => ops.reduceMean(ops.square(ops.sub(ops.predict(model, x), target)));
        using attack = new Computation({
            "models": [model],
            "call": (ops, x, target, epsilon) => {
                const [gradient] = ops.gradients(lossOf(ops, x, target), [x]);
                const moved = ops.add(x, ops.mul(ops.sign(gradient), epsilon));
                return [lossOf(ops, x, target), lossOf(ops, moved, target), ops.abs(gradient)];
            }
        });
        const [before, after, saliency] = await attack.run([x, target, 0.1]);
        assert.ok((await after.data())[0] > (await before.data())[0], "the moved input's loss is higher");
        assert.deepEqual(saliency.shape, x.shape);
        assert.ok((await saliency.data()).every((each) => each >= 0));
        [before, after, saliency].forEach((tensor) => tensor.dispose());
    } finally {
        await model.dispose();
    }
});
