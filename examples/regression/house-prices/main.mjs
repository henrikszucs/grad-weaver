// House prices: a network learns to estimate the price of a house from its area, rooms, age
// and distance to the city centre. The answer is a number, not a class, which makes this
// regression. Shows how to scale inputs and answers for training, a metric in the answer's own
// unit (euros), how to check that the network beats a simple guess, and what it has learned.
//
// Run it:  npm run build && node examples/regression/house-prices/main.mjs
//
// The houses are made up here, from a seed, with prices from a formula plus some randomness,
// so the tutorial needs no files. Real data would come from a file or a database.

import gw from "gradweaver";

const FEATURES = ["area (m²)", "rooms", "age (years)", "distance (km)"];
const BATCH = 32;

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
const random = randomNumbers(8);

// A normally distributed random number (the Box-Muller method).
function gaussian() {
    return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}

// The price in thousands of euros, as this made-up market sets it: by the area, much more near
// the centre, less for older houses, and a little more for every room. The network never sees
// this formula, only houses and their prices.
function marketPrice(area, rooms, age, distance) {
    const location = 0.6 + 1.4 * Math.exp(-distance / 6);
    const condition = 1 - 0.3 * (1 - Math.exp(-age / 25));
    return area * 2.5 * location * condition + 10 * rooms;
}

// A house, and the price it sold for: the market price, give or take about 5%.
function makeHouse() {
    const area = 30 + random() * 170;
    const rooms = Math.max(1, Math.min(6, Math.round(area / 30 + random() * 2 - 1)));
    const age = random() * 100;
    const distance = 0.5 + random() * 29.5;
    return { "features": [area, rooms, age, distance], "price": marketPrice(area, rooms, age, distance) * (1 + gaussian() * 0.05) };
}

const training = Array.from({ "length": 1000 }, makeHouse);
// New houses, kept apart to measure the network on.
const test = Array.from({ "length": 200 }, makeHouse);

// --- Scaling --------------------------------------------------------------------------------

// The features have very different scales: areas in the hundreds, rooms below 7. A network
// learns best when every input has a mean of 0 and a standard deviation of 1, so each feature
// is scaled with the mean and standard deviation of the training houses. (Not of the test
// houses: nothing about them may go into training.) The price is scaled the same way.
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const deviation = (values) => Math.sqrt(mean(values.map((value) => (value - mean(values)) ** 2)));

const featureMeans = FEATURES.map((_, index) => mean(training.map(({ features }) => features[index])));
const featureDeviations = FEATURES.map((_, index) => deviation(training.map(({ features }) => features[index])));
const priceMean = mean(training.map(({ price }) => price));
const priceDeviation = deviation(training.map(({ price }) => price));

const scaleFeatures = (features) => features.map((value, index) => (value - featureMeans[index]) / featureDeviations[index]);
const scalePrice = (price) => (price - priceMean) / priceDeviation;
const unscalePrice = (scaled) => scaled * priceDeviation + priceMean;

// A sample is the four scaled features, and the answer is the scaled price.
function makeDataset(houses) {
    const dataset = new gw.data.Dataset(async ({ features, price }) => ({
        "x": new gw.data.Tensor(scaleFeatures(features), [FEATURES.length]),
        "y": new gw.data.Tensor([scalePrice(price)], [1])
    }), { "batch": BATCH, "shuffle": true });
    dataset.add(...houses);
    return dataset;
}

// --- A metric in euros ----------------------------------------------------------------------

// The mean absolute error: how far off a price is, on average. The network works with scaled
// prices, so the metric multiplies by the scale to report thousands of euros.
class MeanAbsoluteError extends gw.metrics.Metric {
    constructor(options = {}) {
        super(options);
        this.scale = options.scale ?? 1;
    }

    build() {
        this.total = this.addVariable("total", []);
        this.seen = this.addVariable("seen", []);
    }

    update(yTrue, yPred, ops) {
        const errors = ops.reduceSum(ops.abs(ops.sub(yPred, yTrue)));
        ops.assign(this.total, ops.add(ops.read(this.total), ops.cast(errors, "float64")));
        ops.assign(this.seen, ops.add(ops.read(this.seen), ops.cast(ops.dim(yPred, 0), "float64")));
    }

    result(ops) {
        return ops.mul(ops.div(ops.read(this.total), ops.read(this.seen)), this.scale);
    }
}

// --- A simple guess to beat -----------------------------------------------------------------

// Without a network: guess the mean price of the training houses for every house. A network
// that does not do much better than this has not learned anything.
const guessError = mean(test.map(({ price }) => Math.abs(price - priceMean)));
console.log(`Guessing the mean price: off by ${guessError.toFixed(0)} thousand euros on average`);

// --- The network ----------------------------------------------------------------------------

// It ends in one number, without an activation: a price can be any number, and the loss is
// the mean squared error.
const input = new gw.layers.Input({ "shape": [FEATURES.length] });
const first = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(input);
const second = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(first);
const price = new gw.layers.Dense({ "units": 1 }).connect(second);

// The learning rate falls over time: big steps at first, then smaller ones that settle on a
// good answer instead of jumping around it. A step is one batch.
const batchesPerEpoch = Math.ceil(training.length / BATCH);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [price],
    "losses": [new gw.losses.MeanSquaredError()],
    "metrics": [new MeanAbsoluteError({ "scale": priceDeviation })],
    "optimizer": new gw.optimizers.Adam({ "learningRate": (step) => 0.01 * 0.95 ** (step / batchesPerEpoch) })
});

// --- Train ----------------------------------------------------------------------------------

await model.fit(makeDataset(training), {
    "epochs": 60,
    "validationData": makeDataset(test),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 10 === 9) {
                console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(4)}, off by ${logs.metrics.val[0].toFixed(1)} thousand euros on new houses`);
            }
        }
    }
});

// The prices of houses, from the network: scaled in, scaled back out.
async function estimate(houses) {
    using batch = new gw.data.Tensor(houses.flatMap((features) => scaleFeatures(features)), [houses.length, FEATURES.length]);
    using output = await model.predict(batch);
    return Array.from(await output.data(), unscalePrice);
}

// --- Look at some estimates -----------------------------------------------------------------

// The prices vary by about 5% around the market price, which no network can know in advance:
// that part of the error stays.
console.log("\nSome new houses (prices in thousands of euros):");
console.log("  area  rooms   age  distance     sold for   estimate");
const shown = test.slice(0, 6);
const estimates = await estimate(shown.map(({ features }) => features));
shown.forEach(({ features: [area, rooms, age, distance], price: sold }, index) => {
    console.log(`  ${area.toFixed(0).padStart(4)}  ${String(rooms).padStart(5)}  ${age.toFixed(0).padStart(4)}  ${distance.toFixed(1).padStart(8)}  ${sold.toFixed(0).padStart(11)}  ${estimates[index].toFixed(0).padStart(9)}`);
});

// One house moved further and further from the centre: the network has found how the price
// falls with the distance, a curve, though it was only given houses and their prices. It is
// least exact near the centre, where the curve is steep and few of the houses were.
console.log("\nA house of 100 m², 3 rooms, 20 years old, at different distances:");
const distances = [1, 2, 5, 10, 20, 30];
const curve = await estimate(distances.map((distance) => [100, 3, 20, distance]));
distances.forEach((distance, index) => {
    console.log(`  ${String(distance).padStart(2)} km: estimate ${curve[index].toFixed(0).padStart(3)}, market price ${marketPrice(100, 3, 20, distance).toFixed(0).padStart(3)}`);
});

await model.dispose();
