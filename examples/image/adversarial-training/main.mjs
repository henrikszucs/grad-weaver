// Adversarial training: a network that is harder to fool. Two copies of one network learn the
// MNIST digits for an epoch from the same start: one by fit(), and one by a training loop of
// one's own, a Computation that trains it on each batch's images and on copies of them moved to
// fool it, against the weights of that very step (the fast gradient sign method, FGSM, as
// examples/image/adversarial/ makes them). The loop's step uses the model's own loss and
// optimizer (ops.loss(), ops.update()), and its weights stay in the model. Then both copies see
// test images moved against each of them, by more and more.
//
// Run it:  node examples/image/adversarial-training/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). On a GPU both copies
// train on every image, in a few seconds; on the CPU on 6,000 of them.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const DIGITS = 10;
// How far the loop moves each pixel of a training image: a tenth of the way from black to white.
const EPSILON = 0.1;

const mnist = await loadMnist();
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
const onCpu = backend === "wasm" || backend === "js";
console.log(`Training on "${backend}"`);

// Images [count, 28, 28, 1] with pixels from 0 to 1, and their digits one-hot, of a part of MNIST.
function imagesOf(part, first, count) {
    const pixels = Float32Array.from(part.images.subarray(first * PIXELS, (first + count) * PIXELS), (value) => value / 255);
    const digits = new Float32Array(count * DIGITS);
    for (let row = 0; row < count; row++) {
        digits[row * DIGITS + part.labels[first + row]] = 1;
    }
    return { "images": new gw.data.Tensor(pixels, [count, SIZE, SIZE, 1]), "digits": new gw.data.Tensor(digits, [count, DIGITS]) };
}

// A model's file, as bytes.
async function bytesOf(model) {
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk));
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}

// --- Two copies of one network -----------------------------------------------------------------

// The MNIST tutorial's network (examples/image/mnist/). Its file, before it trains, imported
// twice: two models with the same weights, the same loss and an optimizer each.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
const strokes = new gw.layers.Conv2D({ "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
const shapes = new gw.layers.Conv2D({ "filters": 64, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(new gw.layers.MaxPooling2D().connect(strokes));
const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(new gw.layers.Flatten().connect(new gw.layers.MaxPooling2D().connect(shapes)));
const scores = new gw.layers.Dense({ "units": DIGITS }).connect(hidden);
const network = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
    "resources": [resource]
});
const start = await bytesOf(network);
await network.dispose();
const plain = await gw.model.import(start, { "resources": [resource] });
const robust = await gw.model.import(start, { "resources": [resource] });

const trainCount = onCpu ? 6000 : mnist.train.count;
const batch = onCpu ? 32 : 128;
const seconds = (since) => `${((performance.now() - since) / 1000).toFixed(1)} s`;

// --- One copy trained by fit() -----------------------------------------------------------------

// A training sample: one image [28, 28, 1] and its digit one-hot.
const training = new gw.data.Dataset(async (index) => {
    const label = new Float32Array(DIGITS);
    label[mnist.train.labels[index]] = 1;
    const pixels = Float32Array.from(mnist.train.images.subarray(index * PIXELS, (index + 1) * PIXELS), (value) => value / 255);
    return { "x": new gw.data.Tensor(pixels, [SIZE, SIZE, 1]), "y": new gw.data.Tensor(label, [DIGITS]) };
}, { batch, "shuffle": true });
training.add(...Array.from({ "length": trainCount }, (_, index) => index));
let since = performance.now();
await plain.fit(training, { "epochs": 1 });
console.log(`\nBy fit(): an epoch of ${trainCount.toLocaleString("en-US")} images in ${seconds(since)}`);

// --- The other trained on moved images too, by a loop of one's own -----------------------------

// A Computation names the models it runs in "models". In its call():
// - ops.predict(robust, images) runs the model as predict() does, and ops.gradients() takes the
//   gradient of its loss with respect to the images: FGSM moves every pixel by epsilon along its
//   sign, to make the network more wrong, at this step's weights. ops.stopGradient() keeps the
//   moved images a given of the step, so that the weights' gradients do not go back through them.
// - ops.predict(robust, ..., { "training": true }) runs the model's training pass, and
//   ops.loss() gives the loss that fit() minimizes for its outputs (the model's own
//   SoftmaxCrossEntropy): the step's loss is the mean of the clean images' and the moved ones'.
// - ops.weights(robust) gives the weights that the optimizer trains, ops.gradients() the
//   loss's gradient with respect to each, and ops.update() applies the model's own optimizer
//   (Adam, its state kept in the model, as fit() keeps it). Each run is one training step of
//   the model: its weights are written where the model keeps them, so predict(), evaluate(),
//   fit() and export() go on from them.
const adversarially = new gw.ops.Computation({
    "models": [robust],
    "call": (ops, images, digits, epsilon) => {
        const crossEntropy = (scored) => ops.neg(ops.reduceSum(ops.mul(ops.logSoftmax(scored), digits)));
        const [toward] = ops.gradients(crossEntropy(ops.predict(robust, images)), [images]);
        const moved = ops.stopGradient(ops.clip(ops.add(images, ops.mul(ops.sign(toward), epsilon)), 0, 1));
        const loss = ops.mul(ops.add(
            ops.loss(robust, ops.predict(robust, images, { "training": true }), digits),
            ops.loss(robust, ops.predict(robust, moved, { "training": true }), digits)
        ), 0.5);
        ops.update(robust, ops.gradients(loss, ops.weights(robust)));
        return loss;
    }
});

// The training images in batches, in MNIST's own order (which mixes the digits), the last part
// batch left out; the loss read four times along the way.
since = performance.now();
const steps = Math.floor(trainCount / batch);
for (let step = 0; step < steps; step++) {
    const { images, digits } = imagesOf(mnist.train, step * batch, batch);
    const loss = await adversarially.run([images, digits, EPSILON]);
    if ((step + 1) % Math.ceil(steps / 4) === 0 || step === steps - 1) {
        console.log(`  step ${step + 1} of ${steps}: loss ${(await loss.data())[0].toFixed(3)}`);
    }
    [images, digits, loss].forEach((tensor) => tensor.dispose());
}
console.log(`With moved images: the same epoch in ${seconds(since)} (the model's count of steps: ${steps})`);

// --- Both, fooled by more and more -------------------------------------------------------------

// Each copy's answers for test images moved against its own weights (each pixel by epsilon along
// the sign of the loss's gradient), and for the images as they are.
function attackOn(model) {
    return new gw.ops.Computation({
        "models": [model],
        "call": (ops, images, digits, epsilon) => {
            const scored = ops.predict(model, images);
            const [gradient] = ops.gradients(ops.neg(ops.reduceSum(ops.mul(ops.logSoftmax(scored), digits))), [images]);
            const moved = ops.clip(ops.add(images, ops.mul(ops.sign(gradient), epsilon)), 0, 1);
            return ops.argMax(ops.predict(model, moved), -1);
        }
    });
}

const { images, digits } = imagesOf(mnist.test, 0, 1000);
const labels = mnist.test.labels.subarray(0, 1000);
const share = (answers) => answers.reduce((right, answer, row) => right + (answer === labels[row] ? 1 : 0), 0) / answers.length;
const attacks = [attackOn(plain), attackOn(robust)];
console.log("\nAccuracy on 1,000 test images, each pixel moved by epsilon against the copy that answers:");
console.log("  epsilon  by fit()  with moved images");
for (const epsilon of [0, 0.05, 0.1, 0.15, 0.2, 0.25]) {
    const cells = [];
    for (const attack of attacks) {
        using answers = await attack.run([images, digits, epsilon]);
        cells.push(`${(share(await answers.data()) * 100).toFixed(1)}%`);
    }
    console.log(`  ${epsilon.toFixed(2)}     ${cells[0].padEnd(8)}  ${cells[1]}`);
}

[images, digits].forEach((tensor) => tensor.dispose());
[adversarially, ...attacks].forEach((computation) => computation.dispose());
await plain.dispose();
await robust.dispose();
