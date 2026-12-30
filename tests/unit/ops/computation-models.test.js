// ops.predict() in a Computation's call() (src/ops/eager/predict.js), on the CPU: predict()'s values,
// bit for bit, for every kind of layer at several batch sizes; for every kind of model that
// predict() runs: in bfloat16, with a precision plan of integer weights, imported from its file and
// quantized, with master weights and averages, with phases, that generates, and on two resources;
// two models in one call; a model predicted twice; outputs used in the same call.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { bothPredictions, inputsOf, KINDS, numbers, trainedModel } from "../../helpers/computation-models.js";
import { generationModel, TOKENS } from "../../helpers/generation-models.js";
import { CPU, assertSameValues } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { adversaries, samples } from "../../helpers/phased-models.js";

// ops.predict()'s values beside predict()'s, bit for bit, on `inputs` (freed after).
async function agrees(model, inputs, label, options = {}) {
    try {
        const both = await bothPredictions(model, inputs, options);
        both.computed.forEach((values, output) => assertSameValues(values, both.predicted[output], `${label}, output ${output}`));
        return both;
    } finally {
        inputs.forEach((tensor) => tensor.dispose());
    }
}

test("ops.predict gives predict()'s values bit for bit: dense layers through a reshape, a convolution with batch normalization and pooling, attention, an LSTM, two inputs and outputs; at batches 1, 3 and 7", async () => {
    for (const kind of Object.keys(KINDS)) {
        const model = await trainedModel(kind);
        try {
            for (const batch of [1, 3, 7]) {
                const both = await agrees(model, inputsOf(kind, batch, 10 + batch), `${kind} at batch ${batch}`);
                assert.deepEqual(both.resources, both.computed.map(() => "host"));
            }
        } finally {
            await model.dispose();
        }
    }
});

test("of a model in bfloat16 and float16, its declared weights and its masters; of a precision plan of int8 weights", async () => {
    for (const precision of ["bfloat16", "float16"]) {
        const model = await trainedModel("convolution", { "compile": { precision } });
        try {
            for (const weights of ["declared", "master"]) {
                const both = await agrees(model, inputsOf("convolution", 3, 20), `${precision}, ${weights}`, { weights });
                assert.deepEqual(both.dtypes, [precision]);
            }
        } finally {
            await model.dispose();
        }
    }
    const model = await trainedModel("dense");
    const names = Object.keys((await model.getWeights())).filter((name) => name.endsWith("kernel"));
    const planned = await gw.precision.apply(model, { "weights": Object.fromEntries(names.map((name) => [name, "int8"])) });
    try {
        await agrees(planned, inputsOf("dense", 4, 21), "int8 weights");
        await agrees(planned, inputsOf("dense", 4, 21), "int8 weights, masters", { "weights": "master" });
    } finally {
        await Promise.all([model.dispose(), planned.dispose()]);
    }
});

test("of a model imported from its file, and from its file quantized to int8 and int4", async () => {
    const model = await trainedModel("attention");
    try {
        for (const options of [{}, { "quantize": "int8" }, { "quantize": "int4" }]) {
            const imported = await gw.model.import(await exportBytes(model, options));
            try {
                await agrees(imported, inputsOf("attention", 2, 22), `imported ${JSON.stringify(options)}`);
            } finally {
                await imported.dispose();
            }
        }
    } finally {
        await model.dispose();
    }
});

test("of a model's running averages ({ weights: \"average\" }): its weights until its optimizer has updated, then their averages", async () => {
    const network = KINDS.dense("float32");
    const model = await gw.model.create({ "inputs": network.inputs, "outputs": network.outputs, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05, "ema": { "decay": 0.5 } }) });
    try {
        await agrees(model, inputsOf("dense", 3, 23), "before an update", { "weights": "average" });
        const x = inputsOf("dense", 8, 24)[0];
        const data = await x.data();
        const dataset = new gw.data.Dataset(async (k) => ({ "x": new gw.data.Tensor(data.slice(k * 6, k * 6 + 6), [6]), "y": new gw.data.Tensor(numbers(3, k), [3]) }), { "batch": 4 });
        dataset.add(...Array.from({ "length": 8 }, (_, k) => k));
        await model.fit(dataset, { "epochs": 2 });
        x.dispose();
        const declared = await agrees(model, inputsOf("dense", 3, 23), "the weights");
        const averaged = await agrees(model, inputsOf("dense", 3, 23), "the averages", { "weights": "average" });
        assert.notDeepEqual(averaged.computed, declared.computed);
    } finally {
        await model.dispose();
    }
});

test("of a model with phases, its generator alone fed (one value, or null for the input it does not read); of a model that generates", async () => {
    const gan = await gw.model.create(adversaries());
    try {
        await gan.fit(samples(), { "epochs": 1 });
        const noise = new gw.data.Tensor(numbers(12, 25), [4, 3]);
        using computation = new gw.ops.Computation({ "models": [gan], "call": (ops, noise) => [ops.predict(gan, noise), ...ops.predict(gan, [noise, null])] });
        const [alone, ...asArray] = await computation.run([noise]);
        using predicted = await gan.predict(noise);
        assertSameValues(await alone.data(), await predicted.data(), "one value");
        assertSameValues(await asArray[0].data(), await predicted.data(), "an array with null");
        [noise, alone, ...asArray].forEach((tensor) => tensor.dispose());
    } finally {
        await gan.dispose();
    }
    const writer = await generationModel("attention");
    try {
        await agrees(writer, [new gw.data.Tensor(TOKENS.flat(), [2, TOKENS[0].length], { "dtype": "int32" })], "a model that generates");
    } finally {
        await writer.dispose();
    }
});

test("of a model on two resources, its primary's weights", async () => {
    const ids = [];
    for (let k = 0; k < 2; k++) {
        ids.push(await gw.backend.addResource({ "backend": CPU.name }));
    }
    const model = await trainedModel("dense", { "resources": ids });
    try {
        await agrees(model, inputsOf("dense", 5, 26), "on two resources");
    } finally {
        await model.dispose();
        for (const id of ids) {
            await gw.backend.removeResource(id);
        }
    }
});

test("two models in one call, one's outputs the other's inputs; a model predicted twice; its outputs computed on", async () => {
    const generator = await trainedModel("dense");
    const input = new gw.layers.Input({ "shape": [3] });
    const judge = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 1 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    try {
        using x = inputsOf("dense", 4, 27)[0];
        using chained = new gw.ops.Computation({
            "models": [generator, judge],
            "call": (ops, x) => {
                const made = ops.predict(generator, x);
                return [made, ops.predict(judge, made), ops.mul(ops.predict(generator, ops.neg(x)), 2)];
            }
        });
        const [made, judged, twice] = await chained.run([x]);
        using expectedMade = await generator.predict(x);
        using expectedJudged = await judge.predict(expectedMade);
        using negated = await gw.ops.eager.neg(x);
        using other = await generator.predict(negated);
        using doubled = await gw.ops.eager.mul(other, 2);
        assertSameValues(await made.data(), await expectedMade.data(), "the generator's");
        assertSameValues(await judged.data(), await expectedJudged.data(), "the judge's, of the generator's");
        assertSameValues(await twice.data(), await doubled.data(), "the generator's again, times 2");
        [made, judged, twice].forEach((tensor) => tensor.dispose());
    } finally {
        await Promise.all([generator.dispose(), judge.dispose()]);
    }
});
