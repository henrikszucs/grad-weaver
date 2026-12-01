// CIFAR-10: tell ten kinds of things apart in small colour photos: aeroplanes, cars, birds,
// cats, deer, dogs, frogs, horses, ships and lorries. Much harder than MNIST: the objects differ
// in pose, colour, size and background. Shows colour images as input, scaling each colour, a
// convolutional network trained on the GPU, and what convolution layers do better than Dense
// layers.
//
// Run it:  npm run build && node examples/image/cifar10/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadCifar10() downloads it (163 MB, a few minutes). On
// a GPU it trains in about 8 seconds. The CPU is much slower, so there it trains on fewer
// images, for fewer epochs.

import gw from "gradweaver";
import { loadCifar10 } from "../../../datasets/index.mjs";

const SIZE = 32;
const PIXELS = SIZE * SIZE;
// The values of one image: for each pixel, its red, green and blue (channels last).
const IMAGE = PIXELS * 3;

const cifar = await loadCifar10();
const CLASSES = cifar.classes;
console.log(`${cifar.train.count} training images, ${cifar.test.count} test images, of ${CLASSES.join(", ")}`);

// "auto" picks the fastest backend this machine has: WebGPU if there is a GPU (in Node, with
// the "webgpu" package installed), the CPU otherwise ("wasm", in WebAssembly).
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

// On the CPU, an epoch of all 50,000 images would take more than twenty minutes. There the
// tutorial trains on 2,000 of them for 3 epochs and measures on 1,000 test images, which takes a
// few minutes and gives a much lower accuracy. It also trains in smaller batches there: each
// batch is one step of training, so smaller batches make more steps out of the same images. A
// GPU works on all the images of a batch at once, so there larger batches are faster.
const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 2000 : cifar.train.count;
const testCount = onCpu ? 1000 : cifar.test.count;
const epochs = onCpu ? 3 : 4;
const batchSize = onCpu ? 32 : 128;

// --- Scaling ----------------------------------------------------------------------------------

// Each colour is scaled to a mean of 0 and a standard deviation of 1, with the mean and
// deviation of that colour over the training images. (The photos have more blue than red, for
// all the sky and sea in them.)
const sums = [0, 0, 0];
const squares = [0, 0, 0];
for (let i = 0; i < trainCount * IMAGE; i++) {
    // Channels last: the values go red, green, blue, red, green, blue, ...
    const value = cifar.train.images[i] / 255;
    sums[i % 3] += value;
    squares[i % 3] += value * value;
}
const means = sums.map((sum) => sum / (trainCount * PIXELS));
const deviations = squares.map((square, colour) => Math.sqrt(square / (trainCount * PIXELS) - means[colour] ** 2));

// The scaled values of one image.
function scaled(part, index) {
    const values = new Float32Array(IMAGE);
    const start = index * IMAGE;
    for (let i = 0; i < IMAGE; i++) {
        values[i] = (part.images[start + i] / 255 - means[i % 3]) / deviations[i % 3];
    }
    return values;
}

// --- The data -------------------------------------------------------------------------------

// A sample is one image as [32, 32, 3] (height, width, and the three colours of each pixel),
// and its class one-hot.
function makeDataset(part, count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const label = new Float32Array(CLASSES.length);
        label[part.labels[index]] = 1;
        return { "x": new gw.data.Tensor(scaled(part, index), [SIZE, SIZE, 3]), "y": new gw.data.Tensor(label, [CLASSES.length]) };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- The network ------------------------------------------------------------------------------

// Three convolution layers, each followed by pooling. A convolution layer slides small kernels,
// 3 x 3 pixels here, over the image, with the same weights everywhere: what it learns to find
// in one place (an edge, a corner, a patch of fur), it finds in every place. Each layer builds
// on the patterns of the one before, and pooling halves the height and width each time
// (32, 16, 8, 4), so later layers see larger parts of the image. A network of Dense layers
// alone, which has a weight for every pixel and shares none, gets about 51% of the test images
// right: it has to learn a cat in the corner apart from a cat in the middle.
//
// Two more kinds of layer help it learn. BatchNormalization rescales each channel to mean 0 and
// variance 1 over the batch, so that the next layer gets inputs of a steady size while the ones
// before it change; that makes training faster. Dropout sets 30% of the hidden values to zero
// in each training step, a different 30% each time, so the network cannot lean on a few of
// them and must spread what it learns. Both act only while the model trains: for predictions,
// batch normalization uses the averages it kept, and dropout keeps every value. Without them
// the network gets about 70% right after the same four epochs.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 3] });
let features = input;
for (const filters of [32, 64, 64]) {
    features = new gw.layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(features);
    features = new gw.layers.BatchNormalization().connect(features);
    features = new gw.layers.MaxPooling2D().connect(features);
}
const flat = new gw.layers.Flatten().connect(features);
const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(flat);
const dropped = new gw.layers.Dropout({ "rate": 0.3 }).connect(hidden);
const scores = new gw.layers.Dense({ "units": CLASSES.length }).connect(dropped);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.CategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.002 }),
    "resources": [resource]
});

// --- Train ------------------------------------------------------------------------------------

// The accuracy on the training images and on the test images, which the network never trains
// on. Trained for longer, the first keeps rising while the second stops: the network begins to
// learn the training images by heart instead of what the classes look like (overfitting).
// Dropout delays that. It also makes the accuracy on the training images look lower than it is,
// because it is measured while values are dropped.
const start = performance.now();
await model.fit(makeDataset(cifar.train, trainCount, { "batch": batchSize, "shuffle": true }), {
    epochs,
    "validationData": makeDataset(cifar.test, testCount, { "batch": 500 }),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const seconds = (performance.now() - start) / 1000;
            const percent = (value) => `${(value * 100).toFixed(1)}%`;
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on the training images ${percent(logs.metrics.train[0])}, on the test images ${percent(logs.metrics.val[0])} (${seconds.toFixed(0)} s)`);
        }
    }
});

// --- Look at the answers ----------------------------------------------------------------------

// The answer for every test image, 500 images at a time.
const answers = [];
for (let first = 0; first < testCount; first += 500) {
    const count = Math.min(500, testCount - first);
    const values = new Float32Array(count * IMAGE);
    for (let index = 0; index < count; index++) {
        values.set(scaled(cifar.test, first + index), index * IMAGE);
    }
    using batch = new gw.data.Tensor(values, [count, SIZE, SIZE, 3]);
    using output = await model.predict(batch);
    const scoreValues = await output.data();
    for (let row = 0; row < count; row++) {
        const rowScores = Array.from(scoreValues.subarray(row * CLASSES.length, (row + 1) * CLASSES.length));
        answers.push(rowScores.indexOf(Math.max(...rowScores)));
    }
}

// Ten classes, so guessing gets 10%. Things that look alike from afar (cats and dogs, cars and
// lorries) are where most mistakes are.
console.log("\nRecognised, per class:");
CLASSES.forEach((name, label) => {
    const ofClass = answers.filter((_, index) => cifar.test.labels[index] === label);
    const right = ofClass.filter((answer) => answer === label).length;
    console.log(`  ${name.padEnd(11)} ${(right / ofClass.length * 100).toFixed(1)}%`);
});
const pairs = new Map();
answers.forEach((answer, index) => {
    const label = cifar.test.labels[index];
    if (answer !== label) {
        const pair = `${CLASSES[label]} taken for ${CLASSES[answer]}`;
        pairs.set(pair, (pairs.get(pair) ?? 0) + 1);
    }
});
const common = [...pairs].sort((a, b) => b[1] - a[1]).slice(0, 3);
console.log(`\nMost common mistakes: ${common.map(([pair, count]) => `${pair} (${count} times)`).join(", ")}`);

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
