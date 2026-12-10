// The parts every optimizer shares, outside a model (optimizer-steps.js): Adam's and AdamW's
// update graphs as they were before the parts moved into the base class, AMSGrad against a loop
// in doubles, weight decay on any optimizer and the variables it leaves out, clipping by value
// before clipping by norm, and the options and settings of each.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { optimizerFromSettings, optimizerSettings } from "../../../src/optimizers/index.js";
import { assertClose, assertSameValues } from "../../helpers/helpers.js";
import { updateHash, updatesOf } from "../../helpers/optimizer-steps.js";

const { Adam, AdamW } = gw.optimizers;

test("Adam's and AdamW's updates are the graphs they were before every optimizer shared their parts", () => {
    // Pinned with the optimizers of d4933c5, before the shared parts moved into the base class:
    // compiled steps and checkpoints of models trained before are unchanged. A change to how
    // graphs are serialized changes the hashes too; they are then pinned again from the
    // optimizers as they are.
    assert.equal(updateHash(new Adam()), "93448877b0c06e06");
    assert.equal(updateHash(new Adam({ "clipNorm": 1, "beta1": 0 })), "82e18446c44b4cb7");
    assert.equal(updateHash(new AdamW()), "eb52354b30cb4808");
    assert.equal(updateHash(new AdamW({ "weightDecay": 0 })), "93448877b0c06e06");
    // Weight decay is every optimizer's: Adam with AdamW's is AdamW.
    assert.equal(updateHash(new Adam({ "weightDecay": 0.004 })), "eb52354b30cb4808");
});

// Adam as published, or AMSGrad, in doubles: the values of one variable after each of `steps`
// ([{ gradients: [values], learningRate }]), from `start`, and its largest second average.
function adamLoop(start, steps, { beta1 = 0.9, beta2 = 0.999, epsilon = 1e-7, amsgrad = false } = {}) {
    const weight = [...start];
    const m = start.map(() => 0);
    const v = start.map(() => 0);
    const largest = start.map(() => 0);
    return steps.map(({ "gradients": [gradient], learningRate }, index) => {
        const t = index + 1;
        weight.forEach((w, i) => {
            const g = gradient[i];
            m[i] = beta1 * m[i] + (1 - beta1) * g;
            v[i] = beta2 * v[i] + (1 - beta2) * g * g;
            largest[i] = Math.max(largest[i], v[i]);
            weight[i] = w - learningRate * (m[i] / (1 - beta1 ** t)) / (Math.sqrt((amsgrad ? largest[i] : v[i]) / (1 - beta2 ** t)) + epsilon);
        });
        return { "weight": [...weight], "largest": [...largest] };
    });
}

// Gradients that shrink after large ones, so that the second average falls below its largest,
// with zeros, a change of sign and, last, a NaN.
const STEPS = [[4, -2, 0], [0.5, 0.1, 0], [0, -0.1, 1], [-0.2, 0.05, 0], [0.1, 0, -3], [0.01, NaN, 0.01]].map((gradient, index) => ({
    "gradients": [gradient],
    "learningRate": [0.1, 0.1, 0.05, 0.05, 0.02, 0.02][index]
}));

test("AMSGrad divides by the largest second average so far, which it keeps", async () => {
    // A short memory for the second average (beta2), so that it falls well below its largest.
    const options = { "beta2": 0.5 };
    for (const [dtype, tolerance] of [["float64", 1e-12], ["float32", 1e-6]]) {
        const variable = { "name": "w", "shape": [3], dtype, "values": [0.5, -1, 2] };
        const expected = adamLoop(variable.values, STEPS, { ...options, "amsgrad": true });
        const after = await updatesOf(new Adam({ ...options, "amsgrad": true }), [variable], STEPS);
        after.forEach((values, step) => {
            assertClose(values.get("w"), expected[step].weight, tolerance);
            assertClose(values.get("optimizer/w/vhat"), expected[step].largest, tolerance);
        });
        // Without it, Adam divides by the average as it is, and ends elsewhere.
        const adam = await updatesOf(new Adam(options), [variable], STEPS);
        assertClose(adam[4].get("w"), adamLoop(variable.values, STEPS, options)[4].weight, tolerance);
        assert.equal(adam[4].has("optimizer/w/vhat"), false);
        assert.ok(Math.abs(adam[4].get("w")[0] - after[4].get("w")[0]) > 1e-3, `${adam[4].get("w")[0]} ${after[4].get("w")[0]}`);
    }
});

test("every optimizer decays its weights by learningRate * weightDecay of them, but the variables excludeFromWeightDecay names", async () => {
    // Zero gradients, so that Adam's change is 0 and only the decay moves a weight; in float32,
    // as the graph calculates: the factor rounded once, then w - w * factor.
    const variables = [
        { "name": "dense/kernel", "shape": [2], "values": [1, -2] },
        { "name": "dense/bias", "shape": [2], "values": [0.5, 0.25] },
        { "name": "norm/gamma", "shape": [1], "values": [3] }
    ];
    const steps = [0.1, 0.2, 0.05].map((learningRate) => ({ "gradients": [[0, 0], [0, 0], [0]], learningRate }));
    const optimizer = new Adam({ "weightDecay": 0.1, "excludeFromWeightDecay": ["bias", "gamma"] });
    const after = await updatesOf(optimizer, variables, steps);
    let kernel = [1, -2];
    steps.forEach(({ learningRate }, step) => {
        const factor = Math.fround(learningRate * 0.1);
        kernel = kernel.map((w) => Math.fround(w - Math.fround(w * factor)));
        assertSameValues(after[step].get("dense/kernel"), kernel, `kernel after step ${step}`);
        assertSameValues(after[step].get("dense/bias"), [0.5, 0.25], `bias after step ${step}`);
        assertSameValues(after[step].get("norm/gamma"), [3], `gamma after step ${step}`);
    });
    // AdamW's default decay, and its own exclusions.
    const adamW = await updatesOf(new AdamW({ "excludeFromWeightDecay": ["kernel"] }), variables, steps.slice(0, 1));
    assertSameValues(adamW[0].get("dense/kernel"), [1, -2], "AdamW's kernel");
    assertSameValues(adamW[0].get("dense/bias"), [0.5, 0.25].map((w) => Math.fround(w - Math.fround(w * Math.fround(0.1 * 0.004)))), "AdamW's bias");
});

// The gradients optimizer.clip() gives for `gradients` ([{ dtype, values }]): [{ dtype, values }].
function clipped(optimizer, gradients) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const inputs = gradients.map(({ dtype, values }, index) => ops.input(`g${index}`, [values.length], dtype));
    const feeds = Object.fromEntries(gradients.map(({ dtype, values }, index) => [`g${index}`, new Tensor(values, [values.length], { dtype })]));
    const results = run(graph, { feeds, "fetches": optimizer.clip(ops, inputs) });
    Object.values(feeds).forEach((tensor) => tensor.dispose());
    return results.map((tensor) => {
        const result = { "dtype": tensor.dtype, "values": Array.from(tensor[VALUES]) };
        tensor.dispose();
        return result;
    });
}

test("clipValue clips each value of each gradient in its dtype, before clipNorm scales them together", () => {
    const gradients = [
        { "dtype": "float32", "values": [3, -0.5, -4, NaN] },
        { "dtype": "float64", "values": [0.25, -2] },
        { "dtype": "float16", "values": [-2, 0.1] }
    ];
    const byValue = clipped(new Adam({ "clipValue": 1 }), gradients);
    assert.deepEqual(byValue.map(({ dtype }) => dtype), ["float32", "float64", "float16"]);
    assertSameValues(byValue[0].values, [1, -0.5, -1, NaN], "float32");
    assertSameValues(byValue[1].values, [0.25, -1], "float64");
    assertSameValues(byValue[2].values, [-1, 0.0999755859375], "float16");
    // A bound that the gradient's dtype cannot hold still keeps the dtype.
    assert.equal(clipped(new Adam({ "clipValue": 1e5 }), gradients.slice(2))[0].dtype, "float16");

    // Both: the norm is that of the clipped values.
    const finite = [{ "dtype": "float32", "values": [3, -0.5, -4, 0.5] }, gradients[1]];
    const both = clipped(new Adam({ "clipValue": 1, "clipNorm": 1.5 }), finite);
    const values = [[1, -0.5, -1, 0.5], [0.25, -1]];
    const scale = 1.5 / Math.sqrt(values.flat().reduce((sum, value) => sum + value * value, 0));
    values.forEach((expected, index) => assertClose(both[index].values, expected.map((value) => value * scale), 1e-6));
    // clipNorm alone scales the gradients as they are.
    const byNorm = clipped(new Adam({ "clipNorm": 1.5 }), finite);
    const norm = Math.sqrt(finite.flatMap(({ "values": each }) => each).reduce((sum, value) => sum + value * value, 0));
    finite.forEach(({ "values": each }, index) => assertClose(byNorm[index].values, each.map((value) => value * 1.5 / norm), 1e-6));
});

test("the options every optimizer has are checked, and saved where they are not the defaults", () => {
    for (const clipValue of ["1", 0, -1, NaN, Infinity, null]) {
        assert.throws(() => new Adam({ clipValue }), (error) => error instanceof TypeError && /"clipValue" must be a positive number/.test(error.message), String(clipValue));
    }
    for (const weightDecay of ["0.1", -0.1, NaN, Infinity, null]) {
        assert.throws(() => new AdamW({ weightDecay }), /"weightDecay" must be a non-negative finite number/, String(weightDecay));
    }
    for (const excludeFromWeightDecay of ["bias", [""], [1], null]) {
        assert.throws(() => new Adam({ excludeFromWeightDecay }), /"excludeFromWeightDecay" must be an array of non-empty strings/, String(excludeFromWeightDecay));
    }
    for (const amsgrad of ["true", 1, null]) {
        assert.throws(() => new Adam({ amsgrad }), /"amsgrad" must be true or false/, String(amsgrad));
    }
    // The defaults are left out of the settings, but AdamW's decay, which an older file names too.
    assert.deepEqual(optimizerSettings(new Adam()), { "type": "adam", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7 });
    assert.deepEqual(optimizerSettings(new AdamW({ "weightDecay": 0 })), { "type": "adamw", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7, "weightDecay": 0 });
    // Every option, through a file (JSON) and back.
    const exclude = ["bias", "gamma"];
    const options = { "learningRate": 0.01, "clipNorm": 2, "clipValue": 0.5, "weightDecay": 0.01, "excludeFromWeightDecay": exclude, "beta1": 0.8, "beta2": 0.99, "epsilon": 1e-6, "amsgrad": true };
    const settings = optimizerSettings(new Adam(options));
    assert.deepEqual(settings, { "type": "adam", ...options });
    const again = optimizerFromSettings(JSON.parse(JSON.stringify(settings)));
    assert.ok(again instanceof Adam && !(again instanceof AdamW));
    assert.deepEqual(optimizerSettings(again), settings);
    // The optimizer keeps its own copy of the list.
    exclude.push("kernel");
    assert.deepEqual(again.excludeFromWeightDecay, ["bias", "gamma"]);
    assert.deepEqual(settings.excludeFromWeightDecay, ["bias", "gamma"]);
});
