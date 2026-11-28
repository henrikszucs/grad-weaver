// Three spirals: points lie on three arms that wind around the centre of a square, and the
// network learns which arm a point is on. No straight line separates the arms, so the network
// needs hidden layers. Shows how to train for classes: one score per class, a softmax
// cross-entropy loss, an accuracy metric, and reading the answer as the highest score.
//
// Run it:  npm run build && node examples/classification/spirals/main.mjs
//
// The points are made up here, from a seed, so every run trains on the same data.

import gw from "gradweaver";

const CLASSES = ["a", "b", "c"];

// --- The data -------------------------------------------------------------------------------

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
const random = randomNumbers(7);

// A point on arm `label`, the share `t` (0 to 1) of the way out from the centre, a little off.
function spiralPoint(label, t) {
    const angle = (label / CLASSES.length + t * 1.25) * 2 * Math.PI;
    const radius = 0.15 + 0.8 * t;
    return [
        radius * Math.cos(angle) + (random() - 0.5) * 0.15,
        radius * Math.sin(angle) + (random() - 0.5) * 0.15
    ];
}

function makePoints(perClass) {
    const points = [];
    for (let label = 0; label < CLASSES.length; label++) {
        for (let i = 0; i < perClass; i++) {
            points.push({ "point": spiralPoint(label, random()), label });
        }
    }
    return points;
}

// The loader turns one point into one sample. The label becomes "one-hot": 1 for the true
// class and 0 for the others, so [0, 1, 0] means "b".
function makeDataset(points) {
    const dataset = new gw.data.Dataset(async ({ point, label }) => ({
        "x": new gw.data.Tensor(point, [2]),
        "y": new gw.data.Tensor(CLASSES.map((_, index) => (index === label ? 1 : 0)), [CLASSES.length])
    }), { "batch": 32, "shuffle": true });
    dataset.add(...points);
    return dataset;
}

const training = makePoints(300);
// New points from the same spirals, kept apart to measure the network on.
const test = makePoints(100);

// --- The network ----------------------------------------------------------------------------

// It ends in one score per class, without an activation: scores can be any number, and the
// loss turns them into probabilities.
const input = new gw.layers.Input({ "shape": [2] });
const first = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(input);
const second = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(first);
const scores = new gw.layers.Dense({ "units": CLASSES.length }).connect(second);

// The usual loss and metric for picking one class out of several:
// - SoftmaxCrossEntropy: softmax turns the scores of a sample into probabilities that add up
//   to 1, and the loss is -log(the probability of the true class). It is 0 when the network
//   is sure of the right class, and grows without bound when it is sure of a wrong one. It
//   applies softmax itself, which is why the last layer has no activation; calculated from the
//   scores, it cannot overflow or take the log of 0.
// - CategoricalAccuracy: the share of samples whose true class has the highest score.
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.CategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
});

// --- Train ----------------------------------------------------------------------------------

await model.fit(makeDataset(training), {
    "epochs": 60,
    "validationData": makeDataset(test),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 10 === 9) {
                console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on new points ${(logs.metrics.val[0] * 100).toFixed(1)}%`);
            }
        }
    }
});

// --- Read the answers -----------------------------------------------------------------------

// predict() gives the scores. The answer is the class with the highest score.
async function classify(points) {
    using batch = new gw.data.Tensor(points.flat(), [points.length, 2]);
    using result = await model.predict(batch);
    const values = await result.data();
    return points.map((_, row) => {
        const rowScores = Array.from(values.subarray(row * CLASSES.length, (row + 1) * CLASSES.length));
        return rowScores.indexOf(Math.max(...rowScores));
    });
}

// A confusion matrix: how often each true class (a row) got each answer (a column). The
// mistakes are off the diagonal, and show which classes the network mixes up.
const answers = await classify(test.map(({ point }) => point));
const confusion = CLASSES.map(() => CLASSES.map(() => 0));
test.forEach(({ label }, index) => confusion[label][answers[index]]++);
console.log("\nTrue class (rows) against answer (columns), on the new points:");
console.log(`     ${CLASSES.map((name) => name.padStart(5)).join("")}`);
confusion.forEach((row, label) => {
    console.log(`${CLASSES[label].padStart(5)}${row.map((count) => String(count).padStart(5)).join("")}`);
});

// The answer at every point of the square: the regions the network has learned.
const ROWS = 21;
const COLUMNS = 41;
const grid = [];
for (let row = 0; row < ROWS; row++) {
    for (let column = 0; column < COLUMNS; column++) {
        grid.push([column / (COLUMNS - 1) * 2 - 1, 1 - row / (ROWS - 1) * 2]);
    }
}
const regions = await classify(grid);
console.log("\nThe class the network gives each point of the square:");
for (let row = 0; row < ROWS; row++) {
    console.log(regions.slice(row * COLUMNS, (row + 1) * COLUMNS).map((label) => CLASSES[label]).join(""));
}

await model.dispose();
