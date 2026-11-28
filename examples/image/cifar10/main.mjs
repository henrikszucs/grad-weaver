// CIFAR-10: tell ten kinds of things apart in small colour photos: aeroplanes, cars, birds,
// cats, deer, dogs, frogs, horses, ships and lorries. Much harder than MNIST: the objects differ
// in pose, colour, size and background. Shows colour images as input, scaling each colour, a
// larger network trained on the GPU, and where a network of Dense layers reaches its limit.
//
// Run it:  npm run build && node examples/image/cifar10/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm install fills (see
// datasets/README.md); if it is missing, loadCifar10() downloads it (163 MB, a few minutes). On
// a GPU it trains in under a minute. The CPU is much slower, so there it trains on fewer
// images, for fewer epochs.

import gw from "gradweaver";
import { loadCifar10 } from "../../../datasets/index.mjs";

const SIZE = 32;
const PIXELS = SIZE * SIZE;
// The values of one image: three colours of PIXELS each.
const IMAGE = 3 * PIXELS;

const cifar = await loadCifar10();
const CLASSES = cifar.classes;
console.log(`${cifar.train.count} training images, ${cifar.test.count} test images, of ${CLASSES.join(", ")}`);

// "auto" picks the fastest backend this machine has: WebGPU if there is a GPU (in Node, with
// the "webgpu" package installed), the CPU ("js") otherwise.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

// On the CPU, all 50,000 images for 10 epochs would take hours. There the tutorial trains on
// 10,000 of them for 3 epochs, which takes several minutes and gives a lower accuracy.
const onCpu = backend === "js";
const trainCount = onCpu ? 10000 : cifar.train.count;
const epochs = onCpu ? 3 : 10;

// --- Scaling ----------------------------------------------------------------------------------

// Each colour is scaled to a mean of 0 and a standard deviation of 1, with the mean and
// deviation of that colour over the training images. (The photos have more blue than red, for
// all the sky and sea in them.)
const means = [0, 0, 0];
const deviations = [0, 0, 0];
for (let colour = 0; colour < 3; colour++) {
    let sum = 0;
    let squares = 0;
    for (let image = 0; image < trainCount; image++) {
        const start = image * IMAGE + colour * PIXELS;
        for (let i = 0; i < PIXELS; i++) {
            const value = cifar.train.images[start + i] / 255;
            sum += value;
            squares += value * value;
        }
    }
    means[colour] = sum / (trainCount * PIXELS);
    deviations[colour] = Math.sqrt(squares / (trainCount * PIXELS) - means[colour] ** 2);
}

// The scaled values of one image.
function scaled(part, index) {
    const values = new Float32Array(IMAGE);
    for (let colour = 0; colour < 3; colour++) {
        const start = index * IMAGE + colour * PIXELS;
        for (let i = 0; i < PIXELS; i++) {
            values[colour * PIXELS + i] = (part.images[start + i] / 255 - means[colour]) / deviations[colour];
        }
    }
    return values;
}

// --- The data -------------------------------------------------------------------------------

// A sample is one image as [3, 32, 32] (the three colours, each 32 x 32 pixels, which is the
// order the file stores them in), and its class one-hot.
function makeDataset(part, count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const label = new Float32Array(CLASSES.length);
        label[part.labels[index]] = 1;
        return { "x": new gw.data.Tensor(scaled(part, index), [3, SIZE, SIZE]), "y": new gw.data.Tensor(label, [CLASSES.length]) };
    }, options);
    for (let index = 0; index < count; index++) {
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

// --- The network ------------------------------------------------------------------------------

// Two hidden layers of Dense units. The first one alone has 3072 x 512 weights, one for every
// colour of every pixel for each unit.
const input = new gw.layers.Input({ "shape": [3, SIZE, SIZE] });
const flat = new gw.layers.Flatten().connect(input);
const first = new gw.layers.Dense({ "units": 512, "activation": "relu" }).connect(flat);
const second = new gw.layers.Dense({ "units": 256, "activation": "relu" }).connect(first);
const scores = new gw.layers.Dense({ "units": CLASSES.length }).connect(second);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new SoftmaxCrossEntropy()],
    "metrics": [new Accuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.0005 }),
    "resources": [resource]
});

// --- Train ------------------------------------------------------------------------------------

// After a few epochs the loss keeps falling, but the accuracy on the test images stops rising:
// the network begins to learn the training images by heart instead of what the classes look
// like (overfitting). The test images show it because the network never trains on them.
const start = performance.now();
await model.fit(makeDataset(cifar.train, trainCount, { "batch": 128, "shuffle": true }), {
    epochs,
    "validationData": makeDataset(cifar.test, cifar.test.count, { "batch": 1000 }),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const seconds = (performance.now() - start) / 1000;
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on the test images ${(logs.metrics.val[0] * 100).toFixed(1)}% (${seconds.toFixed(0)} s)`);
        }
    }
});

// --- Look at the answers ----------------------------------------------------------------------

// The answer for every test image, 1000 images at a time.
const answers = [];
for (let first = 0; first < cifar.test.count; first += 1000) {
    const count = Math.min(1000, cifar.test.count - first);
    const values = new Float32Array(count * IMAGE);
    for (let index = 0; index < count; index++) {
        values.set(scaled(cifar.test, first + index), index * IMAGE);
    }
    using batch = new gw.data.Tensor(values, [count, 3, SIZE, SIZE]);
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

// Dense layers see each pixel on its own: a cat in the corner and a cat in the middle share no
// weights. That is why they stay far behind convolution layers (planned) on photos like these.

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
