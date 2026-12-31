// A model that holds a model in a Nested layer, in everything else a model does (docs/plans/done/
// 2026-12-31-nested-models.md, step 2), on the CPU, bit for bit against the same layers in one
// model: compile.precision of the outer model; gw.precision's plans over the nested weights by
// their names, and suggest(); a held model with a plan of its own under the outer model's; several
// resources (replicas, rounds, and sections placed by the Nested layer's name or by its layers');
// phases, whose `trains` names the nested weights; ops.predict() and a training loop of one's own
// in a Computation; and generation, refused, naming the layer.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { numbers } from "../../helpers/computation-models.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { bodyBatches, flatAndNested, inBody, nestedModel, predictionsOf } from "../../helpers/nested-models.js";
import { Difference, networkOf, samples, sgd, weightsOf } from "../../helpers/phased-models.js";
import { disposeBatches, fitOn, loopOn, trainingState } from "../../helpers/training-loops.js";

const L = gw.layers;
const adam = () => new gw.optimizers.Adam({ "learningRate": 0.01 });
// A layer of the body of flatAndNested(), by its name in the flat model, as the nested model names it.
const layerInBody = (name) => (["a", "bn", "b"].includes(name) ? `body/${name}` : name);
// A plan of the flat model's names, in the nested model's (or the other way with `back`).
const planIn = (plan, back = false) => {
    const rename = (names, each) => Object.fromEntries(Object.entries(names).map(([name, dtype]) => [back ? name.replace(/^body\//, "").replace(/^optimizer\/body\//, "optimizer/") : each(name), dtype]));
    return { "weights": rename(plan.weights, inBody), "activations": rename(plan.activations, layerInBody) };
};

// Asserts that `flat` and `outer` (flatAndNested()) predict alike and, trained by fit() on the same
// batches, keep every variable alike, bit for bit (the nested model's names under "body/").
async function trainAlike(flat, outer, what, { steps = 3 } = {}) {
    const x = new gw.data.Tensor(numbers(42, 3), [7, 6]);
    assertSameValues((await predictionsOf(outer, x))[0], (await predictionsOf(flat, x))[0], `${what}: prediction`);
    const batches = bodyBatches(steps);
    await fitOn(flat, batches);
    await fitOn(outer, batches);
    const [mine, theirs] = [await trainingState(flat), await trainingState(outer)];
    assert.equal(theirs.step, mine.step);
    assert.deepEqual(Object.keys(theirs.variables).sort(), Object.keys(mine.variables).map(inBody).sort(), what);
    for (const [name, values] of Object.entries(mine.variables)) {
        assertSameValues(theirs.variables[inBody(name)], values, `${what}: ${name}`);
    }
    assertSameValues((await predictionsOf(outer, x))[0], (await predictionsOf(flat, x))[0], `${what}: prediction after training`);
    disposeBatches(batches);
    x.dispose();
}

const disposeAll = (...models) => Promise.all(models.map((model) => model.dispose()));

test("compile.precision of the outer model narrows the nested weights and trains as the same layers in one model do", async () => {
    for (const precision of ["bfloat16", "float16"]) {
        const { flat, held, outer } = await flatAndNested({ "create": () => ({ "compile": { precision } }), "heldCreate": { "compile": undefined } });
        assert.deepEqual(gw.precision.planOf(outer), planIn(gw.precision.planOf(flat)));
        await trainAlike(flat, outer, precision);
        await disposeAll(flat, held, outer);
    }
});

test("gw.precision's plans name the nested weights and layers: apply() as on the same layers in one model, and suggest() finds the same plan", async () => {
    const { flat, held, outer } = await flatAndNested();
    const plan = { "weights": { "a/kernel": "bfloat16", "b/kernel": "fp8_e4m3" }, "activations": { "a": "bfloat16", "bn": "float16" } };
    const [narrowFlat, narrowOuter] = [await gw.precision.apply(flat, plan), await gw.precision.apply(outer, planIn(plan))];
    assert.deepEqual(gw.precision.planOf(narrowOuter), planIn(gw.precision.planOf(narrowFlat)));
    await trainAlike(narrowFlat, narrowOuter, "applied");
    // suggest(): measured on the same data, the same plan.
    const data = () => {
        const dataset = new gw.data.Dataset(async (k) => ({ "x": new gw.data.Tensor(numbers(6, k), [6]), "y": new gw.data.Tensor(numbers(3, k + 40), [3]) }), { "batch": 4 });
        dataset.add(...Array.from({ "length": 12 }, (_, k) => k));
        return dataset;
    };
    const goal = { "maxLossRise": 0.05 };
    const [mine, theirs] = [await gw.precision.suggest(flat, { "data": data(), goal }), await gw.precision.suggest(outer, { "data": data(), goal })];
    assert.deepEqual(theirs.plan, planIn(mine.plan));
    const suggested = await gw.precision.apply(outer, theirs.plan);
    assert.deepEqual(gw.precision.planOf(suggested).weights, { ...gw.precision.planOf(outer).weights, ...theirs.plan.weights });
    await disposeAll(flat, held, outer, narrowFlat, narrowOuter, suggested);
});

test("a held model with a plan of its own keeps it under the outer model's compile.precision, as the same plan does on one model", async () => {
    const { flat, held } = await flatAndNested();
    const planned = await gw.precision.apply(held, { "weights": { "a/kernel": "bfloat16" }, "activations": { "a": "bfloat16" } });
    const outer = await nestedModel(planned, {}, { "name": "body", "head": (layer) => new L.Dense({ "name": "head", "units": 3 }).connect(layer), "optimizer": adam(), "compile": { "precision": "float16" } });
    const { weights, activations } = gw.precision.planOf(outer);
    assert.equal(weights["body/a/kernel"], "bfloat16");
    assert.equal(activations["body/a"], "bfloat16");
    assert.ok(["body/a/bias", "body/b/kernel", "head/kernel"].every((name) => weights[name] === "float16"), JSON.stringify(weights));
    await outer.setWeights(Object.fromEntries(Object.entries(await flat.getWeights()).filter(([name]) => name.startsWith("head/"))));
    // The same plan on the same layers in one model: the outer model's, by the flat model's names.
    const same = await gw.precision.apply(flat, planIn({ weights, activations }, true));
    await trainAlike(same, outer, "a plan under a plan");
    await disposeAll(flat, held, planned, outer, same);
});

test("on several resources: replicas and rounds as the same layers in one model, sections placed by the Nested layer's name or its layers'", async () => {
    const resources = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    try {
        const distributions = {
            "replicas": null,
            "rounds": { "mode": "replicas", "syncEvery": 2 },
            "sections by the Nested layer": { "mode": "sections", "layers": { "body": resources[0], "head": resources[1] } },
            "sections by its layers": { "mode": "sections", "layers": { "body/a": resources[0], "body/bn": resources[0], "body/b": resources[1], "head": resources[1] } }
        };
        for (const [what, distribution] of Object.entries(distributions)) {
            // The flat model's sections name its layers; the outer model's, the nested ones or the Nested layer.
            const flatLayers = distribution?.layers && Object.fromEntries(Object.entries(distribution.layers).flatMap(([name, resource]) => (name === "body" ? ["a", "bn", "b"].map((layer) => [layer, resource]) : [[name.replace(/^body\//, ""), resource]])));
            const { flat, held, outer } = await flatAndNested({
                "create": () => ({ resources, ...(distribution === null ? {} : { "distribution": distribution.layers ? { ...distribution, "layers": flatLayers } : distribution }) }),
                "heldCreate": { "resources": undefined, "distribution": undefined },
                "outerCreate": distribution === null ? {} : { distribution }
            });
            if (distribution?.layers) {
                const sections = outer.distribution().resources.map((resource) => resource.layers);
                assert.deepEqual(sections, flat.distribution().resources.map((resource) => resource.layers.map(layerInBody)), what);
            }
            await trainAlike(flat, outer, what, { "steps": 4 });
            await disposeAll(flat, held, outer);
        }
        // The Nested layer's name, and one of its layers apart: the layer's own name wins.
        const { flat, held, outer } = await flatAndNested();
        const apart = await nestedModel(held, {}, { "name": "body", "head": (layer) => new L.Dense({ "name": "head", "units": 3 }).connect(layer), "optimizer": adam(), resources, "distribution": { "mode": "sections", "layers": { "body": resources[0], "body/b": resources[1], "head": resources[1] } } });
        assert.deepEqual(apart.distribution().resources.map((resource) => resource.layers), [["body/a", "body/bn"], ["body/b", "head"]]);
        await assert.rejects(nestedModel(held, {}, { "name": "body", resources, "distribution": { "mode": "sections", "layers": { "spine": resources[0] } } }), /"distribution.layers" names "spine", but the model's layers that calculate are: body\/a, body\/bn, body\/b/);
        await disposeAll(flat, held, outer, apart);
    } finally {
        for (const id of resources) {
            await gw.backend.removeResource(id);
        }
    }
});

test("phases train the nested weights by their names, as they train the same layers in one model", async () => {
    // Two networks on one input, "a" and "b", each with its objective (phased-models.js); here "a" nested.
    const make = (nested) => {
        const x = new L.Input({ "shape": [3] });
        const wanted = new L.Input({ "shape": [2] });
        const a = nested === null ? networkOf("a", x) : new L.Nested({ "name": "netA", "model": nested }).connect(x);
        const b = networkOf("b", x);
        return {
            "inputs": [x, wanted],
            "outputs": [a, b],
            "phases": [
                { "name": "first", "objectives": [new Difference().connect(a, wanted)], "trains": (name) => (nested === null ? name.startsWith("a") : name.startsWith("netA/")), "optimizer": sgd() },
                { "name": "second", "objectives": [new Difference().connect(b, wanted)], "trains": (name) => name.startsWith("b/"), "optimizer": adam() }
            ]
        };
    };
    const flat = await gw.model.create(make(null));
    const x = new L.Input({ "shape": [3] });
    const held = await gw.model.create({ "inputs": [x], "outputs": [networkOf("a", x)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": sgd() });
    const start = await weightsOf(flat);
    const tensors = (names) => Object.fromEntries(names.map((name) => [name, new gw.data.Tensor(start[name], flat.summary().layers.flatMap((row) => row.weights).find((weight) => weight.name === name).shape)]));
    await held.setWeights(tensors(Object.keys(start).filter((name) => name.startsWith("a"))));
    const phased = await gw.model.create(make(held));
    await phased.setWeights(tensors(Object.keys(start).filter((name) => name.startsWith("b/"))));
    await flat.fit(samples(), { "epochs": 2 });
    await phased.fit(samples(), { "epochs": 2 });
    const [expected, actual] = [await weightsOf(flat), await weightsOf(phased)];
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).map((name) => (name.startsWith("a") ? `netA/${name}` : name)).sort());
    for (const [name, values] of Object.entries(expected)) {
        assert.ok(values.some((value, index) => value !== start[name][index]), `${name} trains`);
        assertSameValues(Float32Array.from(actual[name.startsWith("a") ? `netA/${name}` : name]), Float32Array.from(values), name);
    }
    await disposeAll(flat, held, phased);
});

test("in a Computation: ops.predict() of the outer model, and a training loop of one's own over it, as predict() and fit()", async () => {
    const { flat, held, outer } = await flatAndNested();
    const x = new gw.data.Tensor(numbers(30, 9), [5, 6]);
    const computation = new gw.ops.Computation({ "models": [outer], "call": (ops, given) => [ops.predict(outer, given)] });
    const [computed] = await computation.run([x]);
    assertSameValues(await computed.data(), (await predictionsOf(outer, x))[0], "ops.predict()");
    computed.dispose();
    computation.dispose();
    // The same model twice: one trained by fit(), the other by a loop that writes fit()'s step out.
    const looped = await nestedModel(held, {}, { "name": "body", "head": (layer) => new L.Dense({ "name": "head", "units": 3 }).connect(layer), "optimizer": adam() });
    await looped.setWeights(Object.fromEntries(Object.entries(await outer.getWeights()).filter(([name]) => name.startsWith("head/"))));
    const batches = bodyBatches(3, 80);
    await fitOn(outer, batches);
    await loopOn(looped, batches);
    const [fitted, written] = [await trainingState(outer), await trainingState(looped)];
    assert.equal(written.step, fitted.step);
    for (const [name, values] of Object.entries(fitted.variables)) {
        assertSameValues(written.variables[name], values, `a loop: ${name}`);
    }
    disposeBatches(batches);
    x.dispose();
    await disposeAll(flat, held, outer, looped);
});

test("a model that generates refuses a Nested layer, naming it", async () => {
    const { flat, held, outer } = await flatAndNested();
    await assert.rejects(nestedModel(held, {}, { "name": "body", "generation": true }), /with "generation", every layer must work one step at a time, but layer "body" \(nested\) holds a model, which a model that generates does not run a step at a time yet/);
    await disposeAll(flat, held, outer);
});
