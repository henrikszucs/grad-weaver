// CIFAR-10 with a residual network (ResNet-20): the same task as main.mjs, with a network of 20
// layers in place of 5. Shows residual connections, which let a deep network train at all,
// blocks built by a function, global pooling, a learning rate that warms up and falls, weight
// decay, and images changed a little each time they are shown (augmentation).
//
// Run it:  node examples/image/cifar10/resnet.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadCifar10() downloads it (163 MB, a few minutes). It
// is meant for a GPU, where it trains in a few minutes. On the CPU it trains on a small part of
// the images, to show that it runs: the accuracy there says little.

import gw from "gradweaver";
import { loadCifar10 } from "../../../datasets/index.mjs";

const SIZE = 32;
const PIXELS = SIZE * SIZE;
const IMAGE = PIXELS * 3;

const cifar = await loadCifar10();
const CLASSES = cifar.classes;

const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 1000 : cifar.train.count;
const testCount = onCpu ? 500 : cifar.test.count;
const epochs = onCpu ? 2 : 12;
const batchSize = onCpu ? 32 : 128;

// --- The data -------------------------------------------------------------------------------

// Each colour scaled to a mean of 0 and a standard deviation of 1 over the training images, as
// in main.mjs.
const sums = [0, 0, 0];
const squares = [0, 0, 0];
for (let i = 0; i < trainCount * IMAGE; i++) {
    const value = cifar.train.images[i] / 255;
    sums[i % 3] += value;
    squares[i % 3] += value * value;
}
const means = sums.map((sum) => sum / (trainCount * PIXELS));
const deviations = squares.map((square, colour) => Math.sqrt(square / (trainCount * PIXELS) - means[colour] ** 2));

// The scaled values of one image, moved by (shiftX, shiftY) pixels and mirrored where `flip`
// says; what the move uncovers is 0, the mean.
function scaled(part, index, shiftX = 0, shiftY = 0, flip = false) {
    const values = new Float32Array(IMAGE);
    for (let row = 0; row < SIZE; row++) {
        const fromRow = row - shiftY;
        if (fromRow < 0 || fromRow >= SIZE) {
            continue;
        }
        for (let column = 0; column < SIZE; column++) {
            const fromColumn = (flip ? SIZE - 1 - column : column) - shiftX;
            if (fromColumn < 0 || fromColumn >= SIZE) {
                continue;
            }
            for (let colour = 0; colour < 3; colour++) {
                const value = part.images[index * IMAGE + (fromRow * SIZE + fromColumn) * 3 + colour] / 255;
                values[(row * SIZE + column) * 3 + colour] = (value - means[colour]) / deviations[colour];
            }
        }
    }
    return values;
}

// Augmentation: a deep network can learn 50,000 images by heart. A dataset's loader runs every
// time a sample is needed, so it can give a slightly different image each epoch: moved by up to
// 4 pixels and mirrored half of the time. A mirrored lorry is still a lorry, and the network
// never sees the same picture twice. The random numbers come from a seed, so every run trains
// on the same pictures. (The test images are never changed.)
let seed = 1;
function random() {
    // A small generator (mulberry32): the same numbers on every run.
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function makeDataset(part, count, options, augment) {
    const dataset = new gw.data.Dataset(async (index) => {
        const label = new Float32Array(CLASSES.length);
        label[part.labels[index]] = 1;
        const values = augment
            ? scaled(part, index, Math.floor(random() * 9) - 4, Math.floor(random() * 9) - 4, random() < 0.5)
            : scaled(part, index);
        return { "x": new gw.data.Tensor(values, [SIZE, SIZE, 3]), "y": new gw.data.Tensor(label, [CLASSES.length]) };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- The network ------------------------------------------------------------------------------

// Weight decay: a small pull of every kernel towards 0, which keeps the network from fitting
// the training images with a few very large weights.
const decay = () => new gw.regularizers.L2({ "l2": 1e-4 });

// A convolution followed by batch normalization. The convolution needs no bias: the
// normalization takes the mean away and has a shift of its own.
function convolution(x, filters, strides = 1) {
    const convolved = new gw.layers.Conv2D({ filters, "kernelSize": 3, strides, "padding": "same", "useBias": false, "kernelRegularizer": decay() }).connect(x);
    return new gw.layers.BatchNormalization().connect(convolved);
}

// The residual block: two convolutions whose result is added to the block's input. The block
// then only has to learn what to change (the residual), and a block that learns nothing passes
// its input on. More to the point, the gradient reaches the early layers through the additions
// without passing through every convolution on the way, which is what lets networks of 20,
// 50 or 150 layers train; without the additions, a plain network this deep trains worse than a
// shallow one.
//
// Where a block halves the image and doubles the channels (strides 2), its input no longer
// fits its result, so a 1 x 1 convolution with the same stride makes it fit.
function block(x, filters, strides) {
    const first = new gw.layers.ReLU().connect(convolution(x, filters, strides));
    const second = convolution(first, filters);
    let shortcut = x;
    if (strides !== 1) {
        const fitted = new gw.layers.Conv2D({ filters, "kernelSize": 1, strides, "useBias": false, "kernelRegularizer": decay() }).connect(x);
        shortcut = new gw.layers.BatchNormalization().connect(fitted);
    }
    return new gw.layers.ReLU().connect(new gw.layers.Add().connect(shortcut, second));
}

// ResNet-20 (He et al., 2015, the CIFAR-10 version): a first convolution, then three stages of
// three blocks with 16, 32 and 64 channels at 32 x 32, 16 x 16 and 8 x 8 pixels: 19 convolutions
// and the Dense layer at the end. Global average pooling takes the mean of each channel over
// the image, so the Dense layer has 64 inputs, not 8 x 8 x 64: about 270,000 weights in all,
// fewer than main.mjs's small network has in its Dense layers.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 3] });
let features = new gw.layers.ReLU().connect(convolution(input, 16));
for (const [stage, filters] of [16, 32, 64].entries()) {
    for (let index = 0; index < 3; index++) {
        features = block(features, filters, stage > 0 && index === 0 ? 2 : 1);
    }
}
const pooled = new gw.layers.GlobalAveragePooling2D().connect(features);
const scores = new gw.layers.Dense({ "units": CLASSES.length }).connect(pooled);

// The learning rate rises in a line during the first epoch (while the weights are random, large
// steps would throw the network about), then falls along half a cosine to 0. SGD with momentum
// is what residual networks are usually trained with.
const stepsPerEpoch = Math.ceil(trainCount / batchSize);
const learningRate = new gw.optimizers.schedules.CosineDecay({
    "initialLearningRate": 0.01,
    "warmupTarget": 0.1,
    "warmupSteps": stepsPerEpoch,
    "decaySteps": (epochs - 1) * stepsPerEpoch
});

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.CategoricalAccuracy()],
    "optimizer": new gw.optimizers.SGD({ learningRate, "momentum": 0.9, "nesterov": true }),
    "resources": [resource]
});
const summary = model.summary();
console.log(`${summary.layers.length} layers, ${summary.parameters} weights`);

// --- Train ------------------------------------------------------------------------------------

// The accuracy on the training images is measured on the changed pictures, which are harder than
// the test images: the gap between the two is smaller than it would be without augmentation.
const start = performance.now();
await model.fit(makeDataset(cifar.train, trainCount, { "batch": batchSize, "shuffle": true }, true), {
    epochs,
    "validationData": makeDataset(cifar.test, testCount, { "batch": 500 }, false),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const seconds = (performance.now() - start) / 1000;
            const percent = (value) => `${(value * 100).toFixed(1)}%`;
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on the training images ${percent(logs.metrics.train[0])}, on the test images ${percent(logs.metrics.val[0])} (${seconds.toFixed(1)} s)`);
        }
    }
});

// --- Look at the answers ----------------------------------------------------------------------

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

console.log("\nRecognised, per class:");
CLASSES.forEach((name, label) => {
    const ofClass = answers.filter((_, index) => cifar.test.labels[index] === label);
    const right = ofClass.filter((answer) => answer === label).length;
    console.log(`  ${name.padEnd(11)} ${(right / ofClass.length * 100).toFixed(1)}%`);
});

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
