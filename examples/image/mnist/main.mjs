// MNIST: recognise handwritten digits. 70,000 small grey images of the digits 0 to 9, written
// by about 500 people: the "hello world" of image classification. Shows a real dataset,
// training on the GPU where there is one, and how to look at the mistakes.
//
// Run it:  npm run build && node examples/image/mnist/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm install fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). On a GPU it trains
// in seconds, on the CPU in about two minutes.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const DIGITS = 10;

const mnist = await loadMnist();
console.log(`${mnist.train.count} training images, ${mnist.test.count} test images`);

// "auto" picks the fastest backend this machine has: WebGPU if there is a GPU (in Node, with
// the "webgpu" package installed), the CPU ("js") otherwise.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

// --- The data -------------------------------------------------------------------------------

// A sample is one image as [28, 28], with the pixels scaled from 0 to 1, and its digit one-hot.
function makeDataset(part, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const pixels = new Float32Array(PIXELS);
        for (let i = 0; i < PIXELS; i++) {
            pixels[i] = part.images[index * PIXELS + i] / 255;
        }
        const label = new Float32Array(DIGITS);
        label[part.labels[index]] = 1;
        return { "x": new gw.data.Tensor(pixels, [SIZE, SIZE]), "y": new gw.data.Tensor(label, [DIGITS]) };
    }, options);
    for (let index = 0; index < part.count; index++) {
        dataset.add(index);
    }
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

// The share of images whose true digit has the highest score.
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

// Dense layers, as in the classic MNIST examples: every pixel is an input of the first layer.
// Convolution layers, which are planned, would reach higher accuracy with fewer weights.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE] });
const flat = new gw.layers.Flatten().connect(input);
const hidden = new gw.layers.Dense({ "units": 128, "activation": "relu" }).connect(flat);
const scores = new gw.layers.Dense({ "units": DIGITS }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new SoftmaxCrossEntropy()],
    "metrics": [new Accuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
    "resources": [resource]
});

// --- Train ------------------------------------------------------------------------------------

const start = performance.now();
await model.fit(makeDataset(mnist.train, { "batch": 128, "shuffle": true }), {
    "epochs": 5,
    "validationData": makeDataset(mnist.test, { "batch": 1000 }),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const seconds = (performance.now() - start) / 1000;
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on the test images ${(logs.metrics.val[0] * 100).toFixed(2)}% (${seconds.toFixed(1)} s)`);
        }
    }
});

// --- Look at the answers ----------------------------------------------------------------------

// The answer for every test image, and how sure the network is, 1000 images at a time.
const results = [];
for (let first = 0; first < mnist.test.count; first += 1000) {
    const count = Math.min(1000, mnist.test.count - first);
    const pixels = Float32Array.from(mnist.test.images.subarray(first * PIXELS, (first + count) * PIXELS), (value) => value / 255);
    using batch = new gw.data.Tensor(pixels, [count, SIZE, SIZE]);
    using output = await model.predict(batch);
    const values = await output.data();
    for (let row = 0; row < count; row++) {
        // Softmax, on the host: the scores as probabilities.
        const rowScores = Array.from(values.subarray(row * DIGITS, (row + 1) * DIGITS));
        const largest = Math.max(...rowScores);
        const exps = rowScores.map((score) => Math.exp(score - largest));
        const answer = rowScores.indexOf(largest);
        results.push({ "index": first + row, "digit": mnist.test.labels[first + row], answer, "chance": exps[answer] / exps.reduce((a, b) => a + b, 0) });
    }
}

console.log("\nRecognised, per digit:");
for (let digit = 0; digit < DIGITS; digit++) {
    const ofDigit = results.filter((result) => result.digit === digit);
    const right = ofDigit.filter((result) => result.answer === digit).length;
    console.log(`  ${digit}: ${right} of ${ofDigit.length} (${(right / ofDigit.length * 100).toFixed(1)}%)`);
}

// The digits the network mixes up most often.
const mistakes = results.filter((result) => result.answer !== result.digit);
const pairs = new Map();
for (const { digit, answer } of mistakes) {
    const pair = `${digit} read as ${answer}`;
    pairs.set(pair, (pairs.get(pair) ?? 0) + 1);
}
const common = [...pairs].sort((a, b) => b[1] - a[1]).slice(0, 3);
console.log(`\nMost common mistakes: ${common.map(([pair, count]) => `${pair} (${count} times)`).join(", ")}`);

// Images as text: darker characters for more ink. Each character stands for two pixels, one
// above the other, because characters are about twice as tall as they are wide.
const SHADES = " .:-=+*#%@";
function showImages(items) {
    for (let row = 0; row < SIZE; row += 2) {
        console.log(items.map(({ index }) => {
            let line = "";
            for (let column = 0; column < SIZE; column++) {
                const top = mnist.test.images[index * PIXELS + row * SIZE + column];
                const bottom = mnist.test.images[index * PIXELS + (row + 1) * SIZE + column];
                line += SHADES[Math.min(SHADES.length - 1, Math.floor((top + bottom) / 510 * SHADES.length))];
            }
            return line;
        }).join("    "));
    }
    console.log(items.map(({ digit, answer, chance }) => `${digit}: "${answer}" ${(chance * 100).toFixed(0)}%`.padEnd(SIZE)).join("    "));
}

// Some mistakes, the ones the network was surest of: often digits that people find hard too.
console.log("\nSome mistakes (the digit: \"the answer\" and how sure):\n");
showImages([...mistakes].sort((a, b) => b.chance - a.chance).slice(0, 3));

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
