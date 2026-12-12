// Scaled weights (src/core/dtype/scaled.js): weights used as int8 or int4 codes with a scale per
// channel and trained in float32 masters, through fakeQuantize, whose gradient passes straight
// through (docs/plans/done/2026-12-06-integer-weights.md). Models get them from applyPlan(), the
// edit that a precision plan with int8 or int4 makes. A model file holds their codes and scales
// and predicts exactly what the trained model did; a checkpoint holds their masters and resumes
// exactly; on a CPU, the compiled steps agree with the interpreter bit for bit.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { quantizeValues } from "../../../src/model/quantize.js";
import { applyPlan } from "../../../src/precision/edit.js";
import { currentOf, internalsOf, modelOf } from "../../../src/precision/model.js";
import { assertSameValues, compareWithInterpreter, CPU, newGraph } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Tensor } = gw.data;

const dataset = () => arrayDataset(waveSamples(64), { "batch": 16, "shuffle": true, "seed": 3 });
const PROBE = waveSamples(6).flatMap(({ x }) => x);

// A trained model of two Dense layers, "hidden" and "output", with `layers` before them.
async function trainedModel(layers = []) {
    const input = new gw.layers.Input({ "shape": [8] });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu" }).connect(last);
    const output = new gw.layers.Dense({ "name": "output", "units": 2 }).connect(hidden);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
    await model.fit(dataset(), { "epochs": 3 });
    return model;
}

// A new model from `model`'s values whose weights in `dtypes` (name -> "int8" or "int4") are
// scaled weights: what applyPlan() makes of a plan with those dtypes.
async function scaledCopy(model, dtypes) {
    const internals = internalsOf(model, "scaledCopy()");
    const saved = internals.saved();
    const current = await internals.read((parts) => currentOf(parts, saved));
    const edited = applyPlan(saved, { "weights": new Map(Object.entries(dtypes)), "activations": new Map() });
    return modelOf(edited, current.values, { "resources": current.resources, "compile": current.compile, "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
}

// The values a model keeps of a variable: a scaled weight's master.
function valuesOf(model, name) {
    return internalsOf(model, "valuesOf()").read(async ({ variables }) => Array.from(await variables.hostData(name)));
}

async function predicted(model, options) {
    using input = new Tensor(PROBE, [6, 8]);
    using output = await model.predict(input, options);
    return Array.from(await output.data());
}

// The header of a model file.
function headerOf(bytes) {
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    return JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
}

async function disposeAll(...models) {
    for (const model of models) {
        await model.dispose();
    }
}

test("a scaled weight trains through its rounding, and predicts what a quantized export of its master does", async () => {
    const model = await trainedModel();
    const scaled = await scaledCopy(model, { "hidden/kernel": "int8", "output/kernel": "int8" });
    // Before it trains: the rounded weights are those of the original's quantized export, and
    // the masters the original's weights.
    const exported = await gw.model.import(await exportBytes(model, { "quantize": "int8" }));
    assertSameValues(await predicted(scaled), await predicted(exported), "the copy");
    assertSameValues(await predicted(scaled, { "weights": "master" }), await predicted(model), "its masters");
    const masters = scaled.diagnostics().find((diagnostic) => diagnostic.code === "master-weights");
    assert.deepEqual(masters.variables, ["hidden/kernel", "output/kernel"]);
    assert.match(masters.message, /rounded to int8 codes with a scale per channel of the last axis, and the optimizer updates the float32 master/);

    const before = await valuesOf(scaled, "hidden/kernel");
    await scaled.fit(dataset(), { "epochs": 2 });
    const after = await valuesOf(scaled, "hidden/kernel");
    assert.ok(after.some((value, index) => value !== before[index]), "the master moves");
    const declared = await predicted(scaled);
    assert.notDeepEqual(await predicted(scaled, { "weights": "master" }), declared);

    // The trained masters, as float32 weights of the original, exported quantized: the same
    // values, bit for bit.
    await model.importWeights(await exportBytes(scaled, { "optimizer": true }));
    assertSameValues(await predicted(model), await predicted(scaled, { "weights": "master" }), "the masters loaded");
    const again = await gw.model.import(await exportBytes(model, { "quantize": "int8" }));
    assertSameValues(await predicted(again), declared, "a quantized export of the masters");
    await disposeAll(model, scaled, exported, again);
});

test("a model file holds a scaled weight's codes and scale, and predicts what the model did", async () => {
    const model = await trainedModel();
    const scaled = await scaledCopy(model, { "hidden/kernel": "int8", "output/kernel": "int4" });
    await scaled.fit(dataset(), { "epochs": 1 });
    const bytes = await exportBytes(scaled);
    const header = headerOf(bytes);
    assert.equal(header.graph.format, 5);
    assert.deepEqual(header.variables.map(({ name, role, dtype, byteLength }) => [name, role, dtype, byteLength]), [
        ["hidden/kernel/codes", "weight", "int8", 8 * 16],
        ["hidden/kernel/scale", "weight", "float32", 16 * 4],
        ["hidden/bias", "weight", "float32", 16 * 4],
        ["output/kernel/codes", "weight", "int4", 16 * 2 / 2],
        ["output/kernel/scale", "weight", "float32", 2 * 4],
        ["output/bias", "weight", "float32", 2 * 4]
    ]);
    // Its graph reads them through a dequantize, as a quantized export's does; nothing is kept
    // in a master, so it has no fakeQuantize left.
    assert.ok(!header.graph.nodes.some((node) => node.op === "fakeQuantize"));
    assert.equal(header.graph.nodes.filter((node) => node.op === "dequantize").length, 6);
    assert.ok(header.graph.variables.every(({ dtype, masterDType }) => dtype === masterDType));

    const loaded = await gw.model.import(bytes);
    const expected = await predicted(scaled);
    assertSameValues(await predicted(loaded), expected, "the loaded file");
    // Its codes are not trained: like a quantized export's, only its other weights train.
    const [codes, bias] = [await valuesOf(loaded, "hidden/kernel/codes"), await valuesOf(loaded, "hidden/bias")];
    await loaded.fit(dataset(), { "epochs": 1 });
    assert.deepEqual(await valuesOf(loaded, "hidden/kernel/codes"), codes);
    assert.notDeepEqual(await valuesOf(loaded, "hidden/bias"), bias);
    await disposeAll(model, scaled, loaded);
});

test("a checkpoint holds a scaled weight's master, and training resumes exactly", async () => {
    const model = await trainedModel();
    const scaled = await scaledCopy(model, { "hidden/kernel": "int4" });
    await scaled.fit(dataset(), { "epochs": 1 });
    const checkpoint = await exportBytes(scaled, { "optimizer": true });
    const header = headerOf(checkpoint);
    // The master alone: the codes follow from it.
    assert.deepEqual(header.variables.filter(({ name }) => name === "hidden/kernel").map(({ role, dtype }) => [role, dtype]), [["master", "float32"]]);
    const variable = header.graph.variables.find(({ name }) => name === "hidden/kernel");
    assert.deepEqual([variable.dtype, variable.masterDType], ["int4", "float32"]);
    assert.ok(header.graph.nodes.some((node) => node.op === "fakeQuantize"));

    const resumed = await gw.model.import(checkpoint);
    assertSameValues(await predicted(resumed), await predicted(scaled), "loaded");
    await resumed.fit(dataset(), { "epochs": 1 });
    await scaled.fit(dataset(), { "epochs": 1 });
    assertSameValues(await valuesOf(resumed, "hidden/kernel"), await valuesOf(scaled, "hidden/kernel"), "the masters after an epoch");
    assertSameValues(await predicted(resumed), await predicted(scaled), "after an epoch");

    // A file with codes in the place of the master is refused.
    const { "variables": entries } = header;
    const damaged = JSON.parse(JSON.stringify(header));
    damaged.variables[entries.findIndex(({ name }) => name === "hidden/kernel")].role = "weight";
    const text = new TextEncoder().encode(JSON.stringify(damaged));
    const length = new DataView(checkpoint.buffer, checkpoint.byteOffset).getUint32(8, true);
    const bytes = new Uint8Array(12 + text.length + checkpoint.length - 12 - length);
    bytes.set(checkpoint.subarray(0, 8));
    new DataView(bytes.buffer).setUint32(8, text.length, true);
    bytes.set(text, 12);
    bytes.set(checkpoint.subarray(12 + length), 12 + text.length);
    await assert.rejects(gw.model.import(bytes), /The model file is damaged: it has values for variable "hidden\/kernel", which its graph does not have in that shape and dtype/);
    await disposeAll(model, scaled, resumed);
});

test("export({ quantize }) quantizes the other matrices of a model with scaled weights", async () => {
    const model = await trainedModel();
    const scaled = await scaledCopy(model, { "hidden/kernel": "int8" });
    const bytes = await exportBytes(scaled, { "quantize": "int4" });
    const codes = headerOf(bytes).variables.filter(({ name }) => name.endsWith("/codes")).map(({ name, dtype }) => [name, dtype]);
    assert.deepEqual(codes, [["hidden/kernel/codes", "int8"], ["output/kernel/codes", "int4"]]);
    // As a model whose output kernel is an int4 scaled weight predicts.
    const both = await scaledCopy(model, { "hidden/kernel": "int8", "output/kernel": "int4" });
    const loaded = await gw.model.import(bytes);
    assertSameValues(await predicted(loaded), await predicted(both), "the quantized file");
    await disposeAll(model, scaled, both, loaded);
});

test("a scaled weight that its model assigns is saved by a checkpoint, not as codes", async () => {
    // A layer that decays its own kernel in every training step, which the optimizer does not
    // train (two assignments of a variable in one step are refused).
    class Decaying extends gw.layers.Layer {
        build([shape]) {
            this.kernel = this.addVariable("kernel", [shape.at(-1), 8], { "initializer": new gw.initializers.HeNormal(), "trainable": false });
        }

        call([x], ops, context) {
            if (context.training) {
                ops.assign(this.kernel, ops.mul(ops.read(this.kernel), 0.999));
            }
            return ops.matmul(x, ops.read(this.kernel));
        }
    }
    const model = await trainedModel([new Decaying({ "name": "decaying" })]);
    const scaled = await scaledCopy(model, { "decaying/kernel": "int8" });
    await scaled.fit(dataset(), { "epochs": 1 });
    await assert.rejects(exportBytes(scaled), /export\(\): the scaled weight "decaying\/kernel" cannot be saved as codes and scales, since the model assigns it. A checkpoint \({ optimizer: true }\) saves it/);
    const resumed = await gw.model.import(await exportBytes(scaled, { "optimizer": true }));
    assertSameValues(await predicted(resumed), await predicted(scaled), "the checkpoint");
    await disposeAll(model, scaled, resumed);
});

// The values that the codes and scale of a weight's values in a file stand for, in float32.
function dequantized(values, shape, dtype) {
    const { codes, scale } = quantizeValues(Float32Array.from(values), shape, "float32", dtype);
    return Array.from(Float32Array.from(codes, (code, index) => code * scale[index % shape.at(-1)]));
}

test("importWeights() reads a model file's codes and scales: a scaled weight's master gets the values they stand for", async () => {
    const model = await trainedModel();
    const scaled = await scaledCopy(model, { "hidden/kernel": "int8", "output/kernel": "int4" });
    await scaled.fit(dataset(), { "epochs": 1 });
    // Its own weights: those of the model before the epoch.
    const other = await scaledCopy(model, { "hidden/kernel": "int8", "output/kernel": "int4" });
    await other.importWeights(await exportBytes(scaled));
    assert.deepEqual(await valuesOf(other, "hidden/kernel"), dequantized(await valuesOf(scaled, "hidden/kernel"), [8, 16], "int8"));
    assert.deepEqual(await valuesOf(other, "output/kernel"), dequantized(await valuesOf(scaled, "output/kernel"), [16, 2], "int4"));
    assert.deepEqual(await valuesOf(other, "hidden/bias"), await valuesOf(scaled, "hidden/bias"));
    assertSameValues(await predicted(other), await predicted(scaled), "the copy");
    await disposeAll(model, scaled, other);
});

test("importWeights() reads a quantized export into a float model, with strict or not; codes of another shape are refused", async () => {
    const model = await trainedModel();
    const source = await trainedModel();
    await source.fit(dataset(), { "epochs": 1 });
    const bytes = await exportBytes(source, { "quantize": "int8" });
    const loaded = await gw.model.import(bytes);
    for (const strict of [true, false]) {
        const target = await scaledCopy(model, {});
        await target.importWeights(bytes, { strict });
        assert.deepEqual(await valuesOf(target, "hidden/kernel"), dequantized(await valuesOf(source, "hidden/kernel"), [8, 16], "int8"), `strict: ${strict}`);
        assertSameValues(await predicted(target), await predicted(loaded), `strict: ${strict}`);
        await target.dispose();
    }
    // A layer of another size: the codes' shape is the weight's in the file.
    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 12 }).connect(input);
    const wide = await gw.model.create({ "inputs": [input], "outputs": [hidden], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    await assert.rejects(wide.importWeights(bytes, { "strict": false }), /importWeights\(\): variable "hidden\/kernel" has shape \[8, 16\] in the file, but \[8, 12\] in this model/);
    // A loaded quantized model has the codes and scales themselves, and takes them by name.
    const again = await gw.model.import(await exportBytes(model, { "quantize": "int8" }));
    await again.importWeights(bytes);
    assertSameValues(await predicted(again), await predicted(loaded), "a quantized model");
    await disposeAll(model, source, loaded, wide, again);
});

test("a training step with a scaled weight: the compiled step and the interpreter agree, bit for bit", async () => {
    const device = await CPU.module.createDevice({ "resource": "scaled-weights" });
    const { graph, ops } = newGraph();
    const initialValue = [0.31, -1.2, 0.05, 2.5, -0.7, 0.66, 1.9, -2.2, 0.004, 1.1, -0.35, 0.8];
    const weights = graph.addVariable("weights", [3, 4], { "dtype": "int4", "masterDType": "float32", initialValue });
    const x = ops.input("x", [BATCH, 3]);
    const rounded = ops.read(weights);
    const [master] = rounded.node.inputs;
    const product = ops.matmul(x, rounded);
    const loss = ops.reduceSum(ops.mul(product, product));
    const [gradient] = gradients(graph, ops, loss, [master]);
    ops.assign(weights, ops.sub(master, ops.mul(gradient, 0.01)));
    const step = { "fetches": [loss, rounded], "assigns": graph.nodes.filter((node) => node.op === "assign") };
    const [, values] = compareWithInterpreter(graph, step, { "x": [[1, -2, 0.5, 3, 0.25, -1], [2, 3]] }, { "backend": CPU.name, device });
    // What the step calculated with: the codes of a quantized export, times their scales.
    const { codes, scale } = quantizeValues(Float32Array.from(initialValue), [3, 4], "float32", "int4");
    assert.deepEqual(values, Array.from(Float32Array.from(codes, (code, index) => code * scale[index % 4])));
});
