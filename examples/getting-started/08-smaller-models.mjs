// Make a trained model smaller, for a page that downloads it: find the narrowest float dtypes for
// its weights that keep its accuracy (gw.precision.suggest), make that model (apply), fine-tune it
// with them, and save it in a fraction of the bytes; or make a model narrow from the start (the
// compile option precision). Runs in Node.
//
// Run it:  node examples/getting-started/08-smaller-models.mjs
//
// The data are made up here, from a seed, so every run prints the same.

import gw from "gradweaver";

const FEATURES = 32;
const CLASSES = 4;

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

// Each class has a pattern of 32 numbers; a sample is its class's pattern plus noise.
const patterns = Array.from({ "length": CLASSES }, () => Array.from({ "length": FEATURES }, () => random() * 2 - 1));

function datasetOf(count) {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({
        "x": new gw.data.Tensor(x, [FEATURES]),
        "y": new gw.data.Tensor(y, [CLASSES])
    }), { "batch": 32 });
    for (let i = 0; i < count; i++) {
        const label = i % CLASSES;
        dataset.add({
            "x": patterns[label].map((value) => value + (random() * 2 - 1) * 2),
            "y": Array.from({ "length": CLASSES }, (_, index) => (index === label ? 1 : 0))
        });
    }
    return dataset;
}

const train = datasetOf(1024);
// What the model is measured on: data it did not train on, so that a plan is not fitted to it.
const validation = datasetOf(512);

// --- A model, trained as usual ------------------------------------------------------------------

const input = new gw.layers.Input({ "shape": [FEATURES] });
const hidden1 = new gw.layers.Dense({ "name": "hidden1", "units": 128, "activation": "relu" }).connect(input);
const hidden2 = new gw.layers.Dense({ "name": "hidden2", "units": 128, "activation": "relu" }).connect(hidden1);
const scores = new gw.layers.Dense({ "name": "scores", "units": CLASSES }).connect(hidden2);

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
console.log(`Trained: ${percent(await accuracyOf(model))} right on the validation data.`);

// Every weight is float32 now: 4 bytes a number.
console.log("Its weights:", gw.precision.planOf(model).weights);

// --- Find the narrowest dtypes that keep the accuracy ------------------------------------------

// suggest() measures the model on the data with each weight rounded to each dtype, then narrows
// the weights that cost least first, as long as the accuracy falls by at most one point. fp4 (half
// a byte a number) is tried too.
const suggestion = await gw.precision.suggest(model, {
    "data": validation,
    "goal": { "maxMetricDrop": 0.01 },
    "dtypes": ["float16", "bfloat16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"]
});

console.log(`\nsuggest() measured ${suggestion.evaluations} plans:`);
// Each weight: its dtype, the one planned, its bytes in a file, and the accuracy with only it
// narrowed, in each dtype tried (from the heaviest; one that costs too much ends the list).
for (const weight of suggestion.tensors) {
    const alone = Object.entries(weight.cost).map(([dtype, cost]) => `${dtype} ${percent(suggestion.baseline.metrics[0] - cost)}`).join(", ");
    console.log(`  ${weight.name.padEnd(14)} ${weight.dtype} -> ${weight.planned.padEnd(9)} ${String(weight.bytes.before).padStart(6)} -> ${String(weight.bytes.planned).padStart(6)} bytes   alone: ${alone}`);
}
console.log(`Weights: ${suggestion.baseline.fileBytes} -> ${suggestion.planned.fileBytes} bytes; accuracy ${percent(suggestion.baseline.metrics[0])} -> ${percent(suggestion.planned.metrics[0])}.`);

// The plan is plain data, to look at and change. A bias is a few numbers, whose bytes do not
// matter; keep the last layer's in float32.
const { plan } = suggestion;
delete plan.weights["scores/bias"];

// No backend calculates in fp8 or fp4 yet, so the smaller model is not faster: its diagnostics
// say so (and they list the weights kept in float32 masters, see below).
for (const diagnostic of suggestion.diagnostics.filter((each) => each.code === "dtype-widened")) {
    console.log(`Note: ${diagnostic.message}`);
}

// --- Make the smaller model, and fine-tune it -------------------------------------------------

// A new model; the original does not change. Its weights are kept in float32 ("masters") and
// rounded wherever they are used, so training goes on with the narrow values in place.
const small = await gw.precision.apply(model, plan);
console.log(`\nThe smaller model: ${percent(await accuracyOf(small))} right.`);
await small.fit(train, { "epochs": 3 });
console.log(`Fine-tuned for 3 epochs: ${percent(await accuracyOf(small))} right.`);

// --- Save both, and load the small one ---------------------------------------------------------

async function bytesOf(each) {
    const chunks = [];
    await each.export((chunk) => chunks.push(chunk));
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}

// The file holds the narrow weights in their bits: what a page would download. It also holds the
// model's graph, a little larger in the smaller one (its casts, and a pass that uses the masters).
const [original, smaller] = [await bytesOf(model), await bytesOf(small)];
console.log(`\nmodel.gw: ${original.length} bytes, and ${smaller.length} bytes the smaller one.`);

// Loaded from those bytes, it predicts what the smaller model does. Shown on each class's own
// pattern: the class with the highest score.
const loaded = await gw.model.import(smaller);
const probe = new gw.data.Tensor(patterns.flat(), [CLASSES, FEATURES]);
const [fromFile, fromModel] = [await loaded.predict(probe), await small.predict(probe)];
const [loadedScores, smallScores] = [await fromFile.data(), await fromModel.data()];
const same = loadedScores.every((value, index) => Object.is(value, smallScores[index]));
const classes = Array.from({ "length": CLASSES }, (_, row) => {
    const scoresOfRow = Array.from(loadedScores.subarray(row * CLASSES, (row + 1) * CLASSES));
    return scoresOfRow.indexOf(Math.max(...scoresOfRow));
});
console.log(`Loaded: the classes of the four patterns are ${classes.join(", ")}; the same scores as the smaller model's: ${same}.`);

for (const each of [probe, fromFile, fromModel]) {
    each.dispose();
}

// --- Or narrow from the start ------------------------------------------------------------------

// The compile option `precision` makes a model whose every weight and layer output is in the
// dtype, as a plan giving them all that dtype would; it trains through float32 masters. Its layers
// are the first model's, which a model holds until it is disposed.
await model.dispose();
const narrow = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.CategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.003 }),
    "compile": { "precision": "bfloat16" }
});
await narrow.fit(train, { "epochs": 10 });
console.log(`
Trained in bfloat16 from the start: ${percent(await accuracyOf(narrow))} right, ${(await bytesOf(narrow)).length} bytes.`);

for (const each of [small, loaded, narrow]) {
    await each.dispose();
}
