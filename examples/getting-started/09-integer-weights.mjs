// Integer weights: a trained model's matrices as int8 or int4 codes, with one scale per channel,
// in a fourth or an eighth of their bytes in float32. export() with { quantize } rounds them after
// training, which can cost accuracy; a precision plan with "int8" and "int4" rounds them while
// the model is fine-tuned, so that it learns to work with the rounding (quantization-aware
// training). Runs in Node.
//
// Run it:  node examples/getting-started/09-integer-weights.mjs
//
// The data are made up here, from a seed, so every run prints the same.

import gw from "gradweaver";

const FEATURES = 64;
const CLASSES = 10;

// --- Data -----------------------------------------------------------------------------------

// Random numbers from a seed (the mulberry32 generator), so that every run is the same.
function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
const random = randomNumbers(8);

// Each class has a pattern of 64 numbers; a sample is its class's pattern plus noise. The
// features come in different units, from 1/16 to 8: the weights that read the small ones grow
// large, and with few levels a few large weights make the others coarse.
const units = Array.from({ "length": FEATURES }, (_, k) => 2 ** ((k % 8) - 4));
const patterns = Array.from({ "length": CLASSES }, () => Array.from({ "length": FEATURES }, () => random() * 2 - 1));

function datasetOf(count) {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({
        "x": new gw.data.Tensor(x, [FEATURES]),
        "y": new gw.data.Tensor(y, [CLASSES])
    }), { "batch": 32 });
    for (let i = 0; i < count; i++) {
        const label = i % CLASSES;
        dataset.add({
            "x": patterns[label].map((value, k) => (value + (random() * 2 - 1) * 2) * units[k]),
            "y": Array.from({ "length": CLASSES }, (_, index) => (index === label ? 1 : 0))
        });
    }
    return dataset;
}

const train = datasetOf(1024);
const validation = datasetOf(512);

// --- A model, trained as usual ------------------------------------------------------------------

const input = new gw.layers.Input({ "shape": [FEATURES] });
const hidden = new gw.layers.Dense({ "name": "hidden", "units": 128, "activation": "relu" }).connect(input);
const scores = new gw.layers.Dense({ "name": "scores", "units": CLASSES }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.CategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.003 })
});
await model.fit(train, { "epochs": 10 });

const percent = (value) => `${(value * 100).toFixed(1)}%`;
const accuracyOf = async (each) => (await each.evaluate(validation)).metrics[0];

async function bytesOf(each, options) {
    const chunks = [];
    await each.export((chunk) => chunks.push(chunk), options);
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}

console.log(`Trained: ${percent(await accuracyOf(model))} right; model.gw takes ${(await bytesOf(model)).length} bytes.`);

// --- Rounded after training: export({ quantize }) ----------------------------------------------

// Each matrix (here the two kernels) is saved as codes of 8 or 4 bits, with one scale per channel
// (a unit of a Dense layer, a filter of a Conv2D layer): the largest magnitude in it over the
// largest code, 127 or 7. Biases stay float32. int8 costs next to nothing; int4, with 15 levels,
// may cost more.
for (const dtype of ["int8", "int4"]) {
    const bytes = await bytesOf(model, { "quantize": dtype });
    const loaded = await gw.model.import(bytes);
    console.log(`Exported in ${dtype}: ${bytes.length} bytes, ${percent(await accuracyOf(loaded))} right.`);
    await loaded.dispose();
}

// --- Rounded while fine-tuning: a precision plan -----------------------------------------------

// apply() makes a new model whose kernels are int4: kept in float32 ("masters") and rounded at
// every step to the codes a file will hold, so fit() trains the masters through the rounding.
// Before fine-tuning it is the int4 export. Fine-tune with a smaller learning rate than training's.
const plan = { "weights": { "hidden/kernel": "int4", "scores/kernel": "int4" } };
const small = await gw.precision.apply(model, plan, { "optimizer": new gw.optimizers.Adam({ "learningRate": 0.0003 }) });
console.log(`\nWith int4 kernels: ${percent(await accuracyOf(small))} right.`);
await small.fit(train, { "epochs": 3 });
console.log(`Fine-tuned for 3 epochs: ${percent(await accuracyOf(small))} right.`);

// suggest() chooses too: with "int8" and "int4" among its dtypes, it measures each kernel in each
// (biases and other vectors are not tried), and keeps the accuracy within the goal. Its bytes are
// the weights' alone, the scales counted.
const suggestion = await gw.precision.suggest(model, { "data": validation, "goal": { "maxMetricDrop": 0.01 }, "dtypes": ["int8", "int4"] });
console.log(`suggest(), for at most a point less: ${JSON.stringify(suggestion.plan.weights)}; the weights take ${suggestion.baseline.fileBytes} -> ${suggestion.planned.fileBytes} bytes.`);

// --- Save, and load ------------------------------------------------------------------------------

// The file holds the codes and their scales, as an int4 export does: loaded, it predicts exactly
// what the fine-tuned model does. The rest of a file is the model's graph, a large part of it in a
// model this small; the fine-tuned model's also has the pass that reads the masters (evaluate()
// with { weights: "master" }). A checkpoint (export with { optimizer: true }) holds the float32
// masters instead of the codes, to go on training.
const saved = await bytesOf(small);
const loaded = await gw.model.import(saved);
const probe = new gw.data.Tensor(patterns.flatMap((pattern) => pattern.map((value, k) => value * units[k])), [CLASSES, FEATURES]);
const [fromFile, fromModel] = [await loaded.predict(probe), await small.predict(probe)];
const [loadedScores, smallScores] = [await fromFile.data(), await fromModel.data()];
const same = loadedScores.every((value, index) => Object.is(value, smallScores[index]));
console.log(`\nmodel.gw of the fine-tuned model: ${saved.length} bytes; loaded, the same scores: ${same}.`);

for (const each of [probe, fromFile, fromModel]) {
    each.dispose();
}
for (const each of [model, small, loaded]) {
    await each.dispose();
}
