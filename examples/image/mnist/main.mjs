// MNIST: recognise handwritten digits. 70,000 small grey images of the digits 0 to 9, written
// by about 500 people: the "hello world" of image classification. Shows a convolutional
// network, a real dataset, training on the GPU where there is one, and how to look at the
// mistakes.
//
// Run it:  npm run build && node examples/image/mnist/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). On a GPU it trains
// in about half a minute. The CPU is much slower, so there it trains on fewer images.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const DIGITS = 10;

const mnist = await loadMnist();
console.log(`${mnist.train.count} training images, ${mnist.test.count} test images`);

// "auto" picks the fastest backend this machine has: WebGPU if there is a GPU (in Node, with
// the "webgpu" package installed), the CPU otherwise ("wasm", in WebAssembly).
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

// On the CPU, an epoch of all 60,000 images would take more than ten minutes. There the
// tutorial trains on 6,000 of them for one epoch, and measures on 2,000 test images. It also
// trains in smaller batches there: each batch is one step of training, so smaller batches make
// more steps out of the same images. A GPU works on all the images of a batch at once, so there
// larger batches are faster.
const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 6000 : mnist.train.count;
const testCount = onCpu ? 2000 : mnist.test.count;
const epochs = onCpu ? 1 : 3;
const batchSize = onCpu ? 32 : 128;

// --- The data -------------------------------------------------------------------------------

// A sample is one image as [28, 28, 1]: height, width, and one channel, since the images are
// grey. The pixels are scaled from 0 to 1, and the digit is one-hot.
function makeDataset(part, count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const pixels = new Float32Array(PIXELS);
        for (let i = 0; i < PIXELS; i++) {
            pixels[i] = part.images[index * PIXELS + i] / 255;
        }
        const label = new Float32Array(DIGITS);
        label[part.labels[index]] = 1;
        return { "x": new gw.data.Tensor(pixels, [SIZE, SIZE, 1]), "y": new gw.data.Tensor(label, [DIGITS]) };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- The network ------------------------------------------------------------------------------

// A convolution layer looks at small patches of the image, 3 x 3 pixels here, with the same
// weights everywhere: a kernel that finds a stroke at the top finds it at the bottom too. The
// first layer finds small strokes and corners, the second the shapes made of them. Pooling
// keeps the largest response of each 2 x 2 window, which halves the height and width and makes
// the network care less about exact positions. ("same" padding keeps the size before pooling:
// 28 x 28, then 14 x 14, then 7 x 7.) A network of Dense layers alone, which sees every pixel
// on its own, gets about 97.4% of the test images right.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
const strokes = new gw.layers.Conv2D({ "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
const smaller = new gw.layers.MaxPooling2D().connect(strokes);
const shapes = new gw.layers.Conv2D({ "filters": 64, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(smaller);
const smallest = new gw.layers.MaxPooling2D().connect(shapes);
const flat = new gw.layers.Flatten().connect(smallest);
const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(flat);
const scores = new gw.layers.Dense({ "units": DIGITS }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.CategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
    "resources": [resource]
});

// --- Train ------------------------------------------------------------------------------------

const start = performance.now();
await model.fit(makeDataset(mnist.train, trainCount, { "batch": batchSize, "shuffle": true }), {
    epochs,
    "validationData": makeDataset(mnist.test, testCount, { "batch": 1000 }),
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
for (let first = 0; first < testCount; first += 1000) {
    const count = Math.min(1000, testCount - first);
    const pixels = Float32Array.from(mnist.test.images.subarray(first * PIXELS, (first + count) * PIXELS), (value) => value / 255);
    using batch = new gw.data.Tensor(pixels, [count, SIZE, SIZE, 1]);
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
