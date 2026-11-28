// Image classification: tell circles, squares, triangles and crosses apart in small grey
// images. Shows images as input (a shape of two dimensions, then a Flatten layer), the loss
// and metric for classes, and how to find and look at the mistakes.
//
// Run it:  npm run build && node examples/image/shapes/main.mjs
//
// The images are drawn here, from a seed, so the tutorial needs no files. For images of your
// own, the loader would decode a file into the same kind of Float32Array.

import gw from "gradweaver";

const SIZE = 16;
const CLASSES = ["circle", "square", "triangle", "cross"];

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
const random = randomNumbers(3);

// Whether a pixel at (dx, dy) from the centre of a shape of the given radius is inside it.
const INSIDE = {
    "circle": (dx, dy, r) => dx * dx + dy * dy <= r * r,
    "square": (dx, dy, r) => Math.abs(dx) <= r * 0.8 && Math.abs(dy) <= r * 0.8,
    "triangle": (dx, dy, r) => Math.abs(dy) <= r && Math.abs(dx) <= (dy + r) / 2,
    "cross": (dx, dy, r) => Math.min(Math.abs(dx), Math.abs(dy)) <= r / 3 && Math.max(Math.abs(dx), Math.abs(dy)) <= r
};

// One image: a shape of random size, place and brightness on a noisy background. The values
// go from 0 (black) to 1 (white), row by row.
function drawImage(label) {
    const radius = 4 + random() * 2.5;
    const centreX = radius + random() * (SIZE - 1 - 2 * radius);
    const centreY = radius + random() * (SIZE - 1 - 2 * radius);
    const brightness = 0.6 + random() * 0.4;
    const pixels = new Float32Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            const inside = INSIDE[CLASSES[label]](x - centreX, y - centreY, radius);
            pixels[y * SIZE + x] = Math.min(1, (inside ? brightness : 0) + random() * 0.2);
        }
    }
    return pixels;
}

function makeImages(perClass) {
    const images = [];
    for (let i = 0; i < perClass; i++) {
        for (let label = 0; label < CLASSES.length; label++) {
            images.push({ "pixels": drawImage(label), label });
        }
    }
    return images;
}

// A sample is the image as a [SIZE, SIZE] tensor, and its class one-hot: [0, 0, 1, 0] is a
// triangle.
function makeDataset(images) {
    const dataset = new gw.data.Dataset(async ({ pixels, label }) => ({
        "x": new gw.data.Tensor(pixels, [SIZE, SIZE]),
        "y": new gw.data.Tensor(CLASSES.map((_, index) => (index === label ? 1 : 0)), [CLASSES.length])
    }), { "batch": 32, "shuffle": true });
    dataset.add(...images);
    return dataset;
}

const training = makeImages(600);
// New images, kept apart to measure the network on.
const test = makeImages(100);

// --- A loss and a metric for classes --------------------------------------------------------

// Softmax cross-entropy: -log(the probability of the true class), written so that it never
// takes the log of 0. See classification/spirals/main.mjs for how it works.
class SoftmaxCrossEntropy extends gw.losses.Loss {
    call(yTrue, yPred, ops) {
        const trueScore = ops.reduceSum(ops.mul(yTrue, yPred), [1], true);
        return ops.log(ops.reduceSum(ops.exp(ops.sub(yPred, trueScore)), [1]));
    }
}

// The share of images whose true class has the highest score.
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

// --- The network ----------------------------------------------------------------------------

// The input keeps the image's two dimensions; Flatten lays its rows end to end, because a
// Dense layer takes one row of numbers per sample.
//
// A Dense layer sees every pixel on its own, so it has to learn each shape at every place.
// Convolution layers, which are planned, look for the same patterns everywhere in an image:
// they learn this with fewer weights and fewer images.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE] });
const flat = new gw.layers.Flatten().connect(input);
const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(flat);
const scores = new gw.layers.Dense({ "units": CLASSES.length }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new SoftmaxCrossEntropy()],
    "metrics": [new Accuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.002 })
});

// --- Train ----------------------------------------------------------------------------------

await model.fit(makeDataset(training), {
    "epochs": 15,
    "validationData": makeDataset(test),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 3 === 2) {
                console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on new images ${(logs.metrics.val[0] * 100).toFixed(1)}%`);
            }
        }
    }
});

// --- Look at the answers --------------------------------------------------------------------

// Softmax, on the host: turns one image's scores into probabilities that add up to 1.
function probabilities(scoreRow) {
    const largest = Math.max(...scoreRow);
    const exps = scoreRow.map((score) => Math.exp(score - largest));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((value) => value / sum);
}

// All test images in one batch: [number of images, SIZE, SIZE].
const pixels = new Float32Array(test.length * SIZE * SIZE);
test.forEach((image, index) => pixels.set(image.pixels, index * SIZE * SIZE));
const results = [];
{
    using batch = new gw.data.Tensor(pixels, [test.length, SIZE, SIZE]);
    using output = await model.predict(batch);
    const values = await output.data();
    test.forEach((image, index) => {
        const chances = probabilities(Array.from(values.subarray(index * CLASSES.length, (index + 1) * CLASSES.length)));
        const answer = chances.indexOf(Math.max(...chances));
        results.push({ image, answer, "chance": chances[answer] });
    });
}

// How often each class was recognised.
console.log("\nRecognised, per class:");
CLASSES.forEach((name, label) => {
    const ofClass = results.filter(({ image }) => image.label === label);
    const right = ofClass.filter(({ answer }) => answer === label).length;
    console.log(`  ${name.padEnd(9)} ${right} of ${ofClass.length}`);
});

// Images as text, side by side: darker characters for darker pixels, two per pixel so that
// the shapes keep their proportions.
const SHADES = " .:-=+*#%@";
function showImages(entries) {
    for (let y = 0; y < SIZE; y++) {
        console.log(entries.map(({ image }) => Array.from(image.pixels.subarray(y * SIZE, (y + 1) * SIZE), (value) => SHADES[Math.min(SHADES.length - 1, Math.floor(value * SHADES.length))].repeat(2)).join("")).join("   "));
    }
    console.log(entries.map(({ image, answer, chance }) => `${CLASSES[image.label]}: "${CLASSES[answer]}" ${(chance * 100).toFixed(0)}%`.padEnd(SIZE * 2)).join("   "));
}

// The mistakes teach the most: they show what the network finds hard. If there are none,
// these are the answers it was least sure of.
const mistakes = results.filter(({ image, answer }) => answer !== image.label);
const shown = (mistakes.length > 0 ? mistakes : [...results].sort((a, b) => a.chance - b.chance)).slice(0, 3);
console.log(`\n${mistakes.length > 0 ? "Some mistakes" : "No mistakes; the least sure answers"} (true class: "answer" and how sure):\n`);
showImages(shown);

await model.dispose();
