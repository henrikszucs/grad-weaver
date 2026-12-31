// gw.layers.Nested over every kind of model the library reads
// (docs/plans/done/2026-12-31-nested-models.md, step 1), on the CPU, bit for bit: a model imported
// from a model file, from ONNX, Keras and TensorFlow.js (files the library's own exports make); one
// with a precision plan (bfloat16 and float16, with masters), whose master pass the outer model's
// follows; and one whose weights are int8 and int4 codes, which never train.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { inputsOf, trainedModel } from "../../helpers/computation-models.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { nestedModel, predictionsOf, weightsOf } from "../../helpers/nested-models.js";

// The files of an export with `options`, by name.
async function filesOf(model, options) {
    const files = {};
    await model.export((chunk, file) => {
        files[file] = [...files[file] ?? [], ...chunk];
    }, options);
    return Object.fromEntries(Object.entries(files).map(([name, bytes]) => [name, Uint8Array.from(bytes)]));
}

/** Asserts that a model of one Nested layer over `held` predicts as it, at batches 1, 3 and 7. */
async function predictsAsHeld(held, kind, { dtype = "float32", options = {}, label = kind } = {}) {
    const outer = await nestedModel(held);
    try {
        for (const batch of [1, 3, 7]) {
            const inputs = inputsOf(kind, batch, 20 + batch, dtype);
            const [expected, actual] = [await predictionsOf(held, inputs, options), await predictionsOf(outer, inputs, options)];
            expected.forEach((values, output) => assertSameValues(actual[output], values, `${label}, batch ${batch}, output ${output}`));
            inputs.forEach((tensor) => tensor.dispose());
        }
    } finally {
        await outer.dispose();
    }
}

test("a Nested layer holds a model imported from a model file, ONNX, Keras and TensorFlow.js, and predicts as it", async () => {
    for (const kind of ["dense", "convolution", "two"]) {
        const source = await trainedModel(kind);
        const imports = {
            "gradweaver": async () => gw.model.import(await exportBytes(source)),
            "onnx": async () => gw.model.import((await filesOf(source, { "format": "onnx" }))["model.onnx"]),
            "keras": async () => gw.model.import((await filesOf(source, { "format": "keras" }))["model.keras"]),
            "tfjs": async () => {
                const files = await filesOf(source, { "format": "tfjs" });
                return gw.model.import(files["model.json"], { "files": (name) => files[name] });
            }
        };
        for (const [format, imported] of Object.entries(imports)) {
            const held = await imported();
            await predictsAsHeld(held, kind, { "label": `${kind} through ${format}` });
            await held.dispose();
        }
        await source.dispose();
    }
});

test("a Nested layer holds a model with a precision plan: its weights in their dtypes and masters, its master pass followed", async () => {
    for (const dtype of ["bfloat16", "float16"]) {
        for (const kind of ["dense", "convolution"]) {
            const held = await trainedModel(kind, { dtype });
            await predictsAsHeld(held, kind, { dtype });
            await predictsAsHeld(held, kind, { dtype, "options": { "weights": "master" } });
            // Its weights are the held model's, as kept: masters unrounded.
            const outer = await nestedModel(held);
            const [expected, actual] = [await weightsOf(held, { "weights": "master" }), await weightsOf(outer, { "weights": "master" })];
            for (const [name, values] of Object.entries(expected)) {
                assertSameValues(actual[`held/${name}`], values, `${dtype} ${kind}: ${name}`);
            }
            const { graph } = held[INTERNALS]().built;
            const outerGraph = outer[INTERNALS]().built.graph;
            for (const [name, variable] of graph.variables) {
                if (outerGraph.variables.has(`held/${name}`)) {
                    const copy = outerGraph.getVariable(`held/${name}`);
                    assert.deepEqual([copy.dtype, copy.masterDType], [variable.dtype, variable.masterDType], name);
                }
            }
            await Promise.all([held.dispose(), outer.dispose()]);
        }
    }
});

test("a Nested layer holds a model of int8 and int4 weights, whose codes and scales never train", async () => {
    for (const quantize of ["int8", "int4"]) {
        const source = await trainedModel("convolution");
        const held = await gw.model.import(await exportBytes(source, { quantize }));
        await predictsAsHeld(held, "convolution");
        const outer = await nestedModel(held, { "trainable": true });
        const weights = outer[INTERNALS]().built.graph.variables;
        const codes = [...weights.values()].filter(({ name }) => name.endsWith("/codes") || name.endsWith("/scale"));
        assert.ok(codes.length >= 4, "the kernels are codes and scales");
        assert.ok(codes.every((variable) => !variable.trainable), "codes and scales never train");
        assert.ok([...weights.values()].some((variable) => variable.trainable && variable.name.endsWith("/bias")), "the biases train");
        await Promise.all([source.dispose(), held.dispose(), outer.dispose()]);
    }
});
