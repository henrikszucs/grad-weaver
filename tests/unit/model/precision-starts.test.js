// How a model made with compile.precision starts (src/precision/uniform.js): its variables draw
// their starting values when a store first uses them, as a model in float32 does, and draw the same
// ones, so that its masters start bit for bit where the model without the option starts; a model
// whose weights a file fills draws none of them. Precision float64, which makes the masters
// float64, starts from float32's values widened, as before. The plan behind it:
// docs/plans/done/2026-12-29-faster-bfloat16-starts.md.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const { Input, Dense, LayerNormalization, Embedding, Flatten } = gw.layers;
const { HeNormal, GlorotUniform, RandomUniform, Orthogonal } = gw.initializers;

// `initializer`, its calls of initialize() counted in `counts.calls`.
function counted(initializer, counts) {
    const initialize = initializer.initialize.bind(initializer);
    initializer.initialize = (shape, random) => {
        counts.calls++;
        return initialize(shape, random);
    };
    return initializer;
}

// The model of these tests: an embedding of 6 tokens, two Dense layers around a
// LayerNormalization, every weight drawn but the normalization's; `counts` counts the draws.
function modelOf({ compile, counts = { "calls": 0 }, optimizer = new gw.optimizers.Adam({ "learningRate": 0.01 }) } = {}) {
    const input = new Input({ "shape": [4], "dtype": "int32" });
    const embedded = new Embedding({ "name": "embedded", "inputDim": 6, "outputDim": 3, "embeddingsInitializer": counted(new RandomUniform({ "seed": 4 }), counts) }).connect(input);
    const flat = new Flatten({ "name": "flat" }).connect(embedded);
    const hidden = new Dense({
        "name": "hidden", "units": 16, "activation": "relu",
        "kernelInitializer": counted(new HeNormal({ "seed": 1 }), counts), "biasInitializer": counted(new RandomUniform({ "seed": 3 }), counts)
    }).connect(flat);
    const layered = new LayerNormalization({ "name": "layered" }).connect(hidden);
    const scores = new Dense({ "name": "scores", "units": 2, "kernelInitializer": counted(new Orthogonal({ "seed": 2 }), counts), "biasInitializer": counted(new GlorotUniform({ "seed": 5 }), counts) }).connect(layered);
    return gw.model.create({
        "inputs": [input], "outputs": [scores], compile,
        "losses": [new gw.losses.MeanSquaredError()], optimizer
    });
}

// The optimizer's state in a model file ("optimizer/hidden/kernel/accumulator" and its step), by
// name, as bytes.
function optimizerStateOf(bytes) {
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    const data = bytes.subarray(12 + length);
    return new Map(header.variables.filter(({ role }) => role === "optimizer").map(({ name, offset, byteLength }) => [name, Array.from(data.subarray(offset, offset + byteLength))]));
}

// The values of a model's weights by name (with `master`, as each is kept), each a typed array.
async function valuesOf(model, master = false) {
    const weights = await model.getWeights(master ? { "weights": "master" } : {});
    const values = {};
    for (const [name, tensor] of Object.entries(weights)) {
        values[name] = await tensor.data();
        tensor.dispose();
    }
    return values;
}

const tokens = () => new gw.data.Tensor(Int32Array.of(0, 1, 2, 3, 5, 4, 3, 2), [2, 4], { "dtype": "int32" });

test("a model in float16 or bfloat16 draws its starting values when first used, bit for bit those of float32", async () => {
    const plain = await modelOf();
    const expected = await valuesOf(plain);
    await plain.dispose();
    for (const precision of ["float16", "bfloat16", new gw.dtypes.Float({ "exponentBits": 4, "mantissaBits": 3 })]) {
        const counts = { "calls": 0 };
        const model = await modelOf({ "compile": { precision }, counts });
        assert.equal(counts.calls, 0, `${String(precision)}: nothing is drawn at create()`);
        const masters = await valuesOf(model, true);
        assert.equal(counts.calls, 5, `${String(precision)}: each weight drawn once, when it is read`);
        assert.deepEqual(Object.keys(masters).sort(), Object.keys(expected).sort());
        for (const [name, values] of Object.entries(expected)) {
            assert.equal(masters[name].constructor, Float32Array, name);
            assertSameValues(masters[name], values, `${String(precision)} ${name}`);
        }
        await model.dispose();
    }
});

// The variables that the model made again makes itself, not from its saved form (an optimizer's
// slots), start from their own initializers, as the float32 model's do: Adagrad's
// accumulators from 0.1. Before, they were made at create() and copied.
test("a model in float16 or bfloat16 starts its optimizer's state as the float32 model's", async () => {
    const optimizer = () => new gw.optimizers.Adagrad({ "learningRate": 0.01, "initialAccumulatorValue": 0.1 });
    const plain = await modelOf({ optimizer: optimizer() });
    const expected = optimizerStateOf(await exportBytes(plain, { "optimizer": true }));
    await plain.dispose();
    assert.ok(expected.size >= 5, "an accumulator a weight");
    for (const precision of ["float16", "bfloat16"]) {
        const model = await modelOf({ "compile": { precision }, "optimizer": optimizer() });
        const state = optimizerStateOf(await exportBytes(model, { "optimizer": true }));
        for (const [name, bytes] of expected) {
            assert.deepEqual(state.get(name), bytes, `${precision}: ${name}`);
        }
        await model.dispose();
    }
});

test("a model in bfloat16 whose weights a file fills draws none of them", async () => {
    const source = await modelOf();
    const file = await exportBytes(source);
    const expected = await valuesOf(source);
    await source.dispose();
    const counts = { "calls": 0 };
    const model = await modelOf({ "compile": { "precision": "bfloat16" }, counts });
    await model.importWeights(file);
    using input = tokens();
    using output = await model.predict(input);
    assert.equal(output.dtype, "bfloat16");
    const masters = await valuesOf(model, true);
    for (const [name, values] of Object.entries(expected)) {
        assertSameValues(masters[name], values, name);
    }
    assert.equal(counts.calls, 0);
    await model.dispose();
    // Nor one loaded from it.
    const loaded = await gw.model.import(file, { "compile": { "precision": "bfloat16" } });
    using again = await loaded.predict(input);
    assertSameValues(await again.data(), await output.data(), "the loaded model's prediction");
    await loaded.dispose();
});

test("a model in float64 starts from float32's starting values, widened", async () => {
    const plain = await modelOf();
    const expected = await valuesOf(plain);
    await plain.dispose();
    const model = await modelOf({ "compile": { "precision": "float64" } });
    const values = await valuesOf(model, true);
    for (const [name, each] of Object.entries(expected)) {
        assert.equal(values[name].constructor, Float64Array, name);
        assertSameValues(values[name], Float64Array.from(each), name);
    }
    await model.dispose();
});
