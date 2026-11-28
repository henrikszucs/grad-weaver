// Iris: the classic first dataset. Each of 150 flowers is described by four measurements, and
// the network learns which of three species it belongs to. Shows how to turn a table into
// samples, set aside a test set with the same share of every class, scale the measurements, and
// read a confusion matrix.
//
// Run it:  npm run build && node examples/classification/iris/main.mjs
//
// The data is the measurements R. A. Fisher published in 1936, from the repository's datasets/
// folder, which npm install fills (see datasets/README.md).

import gw from "gradweaver";
import { loadIris } from "../../../datasets/index.mjs";

// --- The data -------------------------------------------------------------------------------

// A table: one row per flower, with the columns sepal_length, sepal_width, petal_length and
// petal_width (in centimetres), and species.
const { rows } = await loadIris();
const SPECIES = [...new Set(rows.map((row) => row.species))];
const flowers = rows.map((row) => ({
    "measurements": [row.sepal_length, row.sepal_width, row.petal_length, row.petal_width],
    "species": SPECIES.indexOf(row.species)
}));
console.log(`${flowers.length} flowers of the species ${SPECIES.join(", ")}`);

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
const random = randomNumbers(1);

// Puts an array in random order (the Fisher-Yates shuffle).
function shuffle(items) {
    for (let i = items.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [items[i], items[j]] = [items[j], items[i]];
    }
    return items;
}

// The test set: 10 random flowers of each species, which the network never trains on. Taking
// the same number from each species keeps the test fair; with only 150 flowers, a plain random
// choice could leave one species almost out.
const training = [];
const test = [];
SPECIES.forEach((_, species) => {
    const ofSpecies = shuffle(flowers.filter((flower) => flower.species === species));
    test.push(...ofSpecies.slice(0, 10));
    training.push(...ofSpecies.slice(10));
});

// Each measurement is scaled to a mean of 0 and a standard deviation of 1, with the mean and
// deviation of the training flowers. Petal widths go up to 2.5, sepal lengths up to 7.9: scaled,
// they count alike at the start of training.
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const means = [0, 1, 2, 3].map((index) => mean(training.map(({ measurements }) => measurements[index])));
const deviations = [0, 1, 2, 3].map((index) => Math.sqrt(mean(training.map(({ measurements }) => (measurements[index] - means[index]) ** 2))));
const scale = (measurements) => measurements.map((value, index) => (value - means[index]) / deviations[index]);

// A sample is the four scaled measurements, and the species one-hot: [0, 1, 0] is the second.
function makeDataset(items) {
    const dataset = new gw.data.Dataset(async ({ measurements, species }) => ({
        "x": new gw.data.Tensor(scale(measurements), [4]),
        "y": new gw.data.Tensor(SPECIES.map((_, index) => (index === species ? 1 : 0)), [SPECIES.length])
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

// The share of flowers whose true species has the highest score.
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

// Small, because the data is small: four numbers in, one score per species out.
const input = new gw.layers.Input({ "shape": [4] });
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

await model.fit(makeDataset(training), {
    "epochs": 60,
    "validationData": makeDataset(test),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 15 === 14) {
                console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on the test flowers ${(logs.metrics.val[0] * 100).toFixed(1)}%`);
            }
        }
    }
});

// --- Look at the answers ----------------------------------------------------------------------

// The probability of each species for each flower: the scores through softmax.
async function classify(items) {
    using batch = new gw.data.Tensor(items.flatMap(scale), [items.length, 4]);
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

// A confusion matrix: how often each true species (a row) got each answer (a column). Setosa is
// easy to tell apart; versicolor and virginica overlap a little, so any mistakes are there.
const answers = (await classify(test.map(({ measurements }) => measurements))).map((chances) => chances.indexOf(Math.max(...chances)));
const confusion = SPECIES.map(() => SPECIES.map(() => 0));
test.forEach(({ species }, index) => confusion[species][answers[index]]++);
const width = Math.max(...SPECIES.map((name) => name.length)) + 2;
console.log("\nTrue species (rows) against answer (columns), on the test flowers:");
console.log(`${"".padStart(width)}${SPECIES.map((name) => name.padStart(width)).join("")}`);
confusion.forEach((row, species) => {
    console.log(`${SPECIES[species].padStart(width)}${row.map((count) => String(count).padStart(width)).join("")}`);
});

// Flowers measured by hand: sepal length, sepal width, petal length, petal width.
console.log("\nThree new flowers:");
const found = [[5.0, 3.4, 1.5, 0.2], [6.1, 2.8, 4.6, 1.4], [6.9, 3.1, 5.6, 2.2]];
const chances = await classify(found);
found.forEach((measurements, index) => {
    const best = chances[index].indexOf(Math.max(...chances[index]));
    console.log(`  ${measurements.map((value) => value.toFixed(1)).join(" ")} cm: ${SPECIES[best]}, ${(chances[index][best] * 100).toFixed(1)}%`);
});

await model.dispose();
