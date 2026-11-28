// Palmer penguins: tell three penguin species apart by their bills, flippers and weight, and by
// the island they were seen on. Real data has gaps, and words as well as numbers: this shows
// how to leave out incomplete rows, turn categories (the island, the sex) into numbers with
// one-hot encoding, and scale measurements of very different sizes (millimetres and grams).
//
// Run it:  npm run build && node examples/classification/penguins/main.mjs
//
// The data is 344 penguins measured at Palmer Station in Antarctica from 2007 to 2009, from the
// repository's datasets/ folder, which npm install fills (see datasets/README.md).

import gw from "gradweaver";
import { loadPenguins } from "../../../datasets/index.mjs";

const MEASUREMENTS = ["bill length (mm)", "bill depth (mm)", "flipper length (mm)", "body mass (g)"];
const COLUMNS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"];
const ISLANDS = ["Biscoe", "Dream", "Torgersen"];
const SEXES = ["female", "male"];

// --- The data -------------------------------------------------------------------------------

// A table: one row per penguin, with the columns species, island, the four measurements, sex
// and year. A value that was not recorded is null.
const { rows } = await loadPenguins();

// Two penguins have no measurements at all; they are left out. Nine more lack only the sex,
// which the encoding below can handle.
const complete = rows.filter((row) => COLUMNS.every((column) => row[column] !== null));
const SPECIES = [...new Set(complete.map((row) => row.species))];
const penguins = complete.map((row) => ({
    "measurements": COLUMNS.map((column) => row[column]),
    "island": row.island,
    "sex": row.sex,
    "species": SPECIES.indexOf(row.species)
}));
console.log(`${rows.length} penguins, ${penguins.length} with measurements, of the species ${SPECIES.join(", ")}`);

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
const random = randomNumbers(2);

// Puts an array in random order (the Fisher-Yates shuffle).
function shuffle(items) {
    for (let i = items.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [items[i], items[j]] = [items[j], items[i]];
    }
    return items;
}

// The test set: a fifth of each species, which the network never trains on. The species are
// not equally common (there are twice as many Adélie as Chinstrap penguins), and the test set
// keeps their shares.
const training = [];
const test = [];
SPECIES.forEach((_, species) => {
    const ofSpecies = shuffle(penguins.filter((penguin) => penguin.species === species));
    const count = Math.round(ofSpecies.length / 5);
    test.push(...ofSpecies.slice(0, count));
    training.push(...ofSpecies.slice(count));
});

// --- From a penguin to numbers ----------------------------------------------------------------

// The measurements have very different scales: body masses are thousands of grams, bill depths
// a few dozen millimetres. Each is scaled to a mean of 0 and a standard deviation of 1, with the
// mean and deviation of the training penguins.
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const means = MEASUREMENTS.map((_, index) => mean(training.map(({ measurements }) => measurements[index])));
const deviations = MEASUREMENTS.map((_, index) => Math.sqrt(mean(training.map(({ measurements }) => (measurements[index] - means[index]) ** 2))));
MEASUREMENTS.forEach((name, index) => {
    const values = penguins.map(({ measurements }) => measurements[index]);
    console.log(`  ${name.padEnd(20)} from ${Math.min(...values)} to ${Math.max(...values)}, scaled by ${deviations[index].toFixed(1)}`);
});

// One-hot: a category becomes one number per possible value, 1 for the penguin's own value and
// 0 for the others. Numbering the islands 0, 1, 2 instead would tell the network that Dream lies
// between Biscoe and Torgersen, which means nothing. An unknown value (a sex of null) is all 0.
const oneHot = (value, values) => values.map((candidate) => (candidate === value ? 1 : 0));

// The 9 numbers the network sees: 4 scaled measurements, 3 for the island, 2 for the sex.
const encode = ({ measurements, island, sex }) => [
    ...measurements.map((value, index) => (value - means[index]) / deviations[index]),
    ...oneHot(island, ISLANDS),
    ...oneHot(sex, SEXES)
];
const FEATURES = MEASUREMENTS.length + ISLANDS.length + SEXES.length;

// A sample is those numbers, and the species one-hot.
function makeDataset(items) {
    const dataset = new gw.data.Dataset(async (penguin) => ({
        "x": new gw.data.Tensor(encode(penguin), [FEATURES]),
        "y": new gw.data.Tensor(oneHot(penguin.species, SPECIES.map((_, index) => index)), [SPECIES.length])
    }), { "batch": 16, "shuffle": true });
    dataset.add(...items);
    return dataset;
}

// --- A loss and a metric for classes ----------------------------------------------------------

// Softmax cross-entropy: -log(the probability of the true class), written so that it never
// takes the log of 0. See classification/spirals/main.mjs for how it works.
class SoftmaxCrossEntropy extends gw.losses.Loss {
    call(yTrue, yPred, ops) {
        const trueScore = ops.reduceSum(ops.mul(yTrue, yPred), [1], true);
        return ops.log(ops.reduceSum(ops.exp(ops.sub(yPred, trueScore)), [1]));
    }
}

// The share of penguins whose true species has the highest score.
class Accuracy extends gw.metrics.Metric {
    build() {
        this.right = this.addVariable("right", []);
        this.seen = this.addVariable("seen", []);
    }

    update(yTrue, yPred, ops) {
        const trueScore = ops.reduceSum(ops.mul(yTrue, yPred), [1], true);
        const higher = ops.reduceSum(ops.cast(ops.greater(yPred, trueScore), "float32"), [1]);
        const right = ops.reduceSum(ops.cast(ops.greater(0.5, higher), "float64"));
        ops.assign(this.right, ops.add(ops.read(this.right), right));
        ops.assign(this.seen, ops.add(ops.read(this.seen), ops.cast(ops.dim(yPred, 0), "float64")));
    }

    result(ops) {
        return ops.div(ops.read(this.right), ops.read(this.seen));
    }
}

// --- The network ------------------------------------------------------------------------------

const input = new gw.layers.Input({ "shape": [FEATURES] });
const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(input);
const scores = new gw.layers.Dense({ "units": SPECIES.length }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new SoftmaxCrossEntropy()],
    "metrics": [new Accuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
});

// --- Train ------------------------------------------------------------------------------------

console.log("");
await model.fit(makeDataset(training), {
    "epochs": 40,
    "validationData": makeDataset(test),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 10 === 9) {
                console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on the test penguins ${(logs.metrics.val[0] * 100).toFixed(1)}%`);
            }
        }
    }
});

// --- Look at the answers ----------------------------------------------------------------------

// The probability of each species for each penguin: the scores through softmax.
async function classify(items) {
    using batch = new gw.data.Tensor(items.flatMap(encode), [items.length, FEATURES]);
    using output = await model.predict(batch);
    const values = await output.data();
    return items.map((_, row) => {
        const rowScores = Array.from(values.subarray(row * SPECIES.length, (row + 1) * SPECIES.length));
        const largest = Math.max(...rowScores);
        const exps = rowScores.map((score) => Math.exp(score - largest));
        const sum = exps.reduce((a, b) => a + b, 0);
        return exps.map((value) => value / sum);
    });
}

// A confusion matrix: how often each true species (a row) got each answer (a column).
const answers = (await classify(test)).map((chances) => chances.indexOf(Math.max(...chances)));
const confusion = SPECIES.map(() => SPECIES.map(() => 0));
test.forEach(({ species }, index) => confusion[species][answers[index]]++);
console.log("\nTrue species (rows) against answer (columns), on the test penguins:");
console.log(`${"".padStart(11)}${SPECIES.map((name) => name.padStart(11)).join("")}`);
confusion.forEach((row, species) => {
    console.log(`${SPECIES[species].padStart(11)}${row.map((count) => String(count).padStart(11)).join("")}`);
});

// Two penguins described by hand. The second one's sex is not known.
console.log("\nTwo new penguins:");
const found = [
    { "measurements": [47.5, 15.0, 218, 5000], "island": "Biscoe", "sex": "male" },
    { "measurements": [50.0, 19.0, 196, 3800], "island": "Dream", "sex": null }
];
const chances = await classify(found);
found.forEach(({ measurements, island }, index) => {
    const best = chances[index].indexOf(Math.max(...chances[index]));
    console.log(`  bill ${measurements[0]} x ${measurements[1]} mm, flipper ${measurements[2]} mm, ${measurements[3]} g, on ${island}: ${SPECIES[best]}, ${(chances[index][best] * 100).toFixed(1)}%`);
});

await model.dispose();
