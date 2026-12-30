// Adversarial images: what a trained network looks at, and how little it takes to fool it. A
// network learns the MNIST digits for an epoch; then a Computation runs it with ops.predict() and
// takes gradients through it with respect to the image, not the weights. The gradient's size at
// each pixel is a saliency map: which pixels move the answer most. Moving every pixel a little
// along the sign of the loss's gradient (the fast gradient sign method, FGSM) makes images that
// look the same to us and that the network gets wrong.
//
// Run it:  node examples/image/adversarial/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). On a GPU it trains on
// every image, in a few seconds; on the CPU on 6,000 of them.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const DIGITS = 10;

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

// --- A network that knows the digits ----------------------------------------------------------

// The MNIST tutorial's network (examples/image/mnist/), trained for one epoch: about 98% of the
// test images right.
const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
const strokes = new gw.layers.Conv2D({ "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
const shapes = new gw.layers.Conv2D({ "filters": 64, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(new gw.layers.MaxPooling2D().connect(strokes));
const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(new gw.layers.Flatten().connect(new gw.layers.MaxPooling2D().connect(shapes)));
const scores = new gw.layers.Dense({ "units": DIGITS }).connect(hidden);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SoftmaxCrossEntropy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
    "resources": [resource]
});

// A training sample: one image [28, 28, 1] and its digit one-hot.
const trainCount = onCpu ? 6000 : mnist.train.count;
const training = new gw.data.Dataset(async (index) => {
    const label = new Float32Array(DIGITS);
    label[mnist.train.labels[index]] = 1;
    const pixels = Float32Array.from(mnist.train.images.subarray(index * PIXELS, (index + 1) * PIXELS), (value) => value / 255);
    return { "x": new gw.data.Tensor(pixels, [SIZE, SIZE, 1]), "y": new gw.data.Tensor(label, [DIGITS]) };
}, { "batch": onCpu ? 32 : 128, "shuffle": true });
training.add(...Array.from({ "length": trainCount }, (_, index) => index));
await model.fit(training, { "epochs": 1 });

// --- Gradients through the network ------------------------------------------------------------

// A Computation names the models it runs in "models"; its call() runs one with ops.predict(),
// which gives what model.predict() gives, as values of the call. So ops.gradients() goes through
// the network, here to the images. The weights are read where the model keeps them: nothing is
// copied, and a run after more training sees the new weights.
//
// The loss is the softmax cross-entropy of each image (the loss the network was trained with).
// Its gradient with respect to an image says how to change each pixel to make the network more
// wrong; FGSM moves every pixel by epsilon in that direction (its sign), and keeps it within 0 and 1.
const attack = new gw.ops.Computation({
    "models": [model],
    "call": (ops, images, digits, epsilon) => {
        const scored = ops.predict(model, images);
        const loss = ops.neg(ops.reduceSum(ops.mul(ops.logSoftmax(scored), digits)));
        const [gradient] = ops.gradients(loss, [images]);
        const moved = ops.clip(ops.add(images, ops.mul(ops.sign(gradient), epsilon)), 0, 1);
        // The answers for the moved images, from the same network, in the same call.
        return [moved, ops.argMax(ops.predict(model, moved), -1), ops.argMax(scored, -1)];
    }
});

// The saliency map: the gradient of the score of the image's own digit (before softmax), whose
// size at each pixel says how much that pixel moves the answer.
const saliency = new gw.ops.Computation({
    "models": [model],
    "call": (ops, images, digits) => {
        const [gradient] = ops.gradients(ops.reduceSum(ops.mul(ops.predict(model, images), digits)), [images]);
        return ops.abs(gradient);
    }
});

// --- How much it takes ----------------------------------------------------------------------

// 1,000 test images, moved by more and more. An epsilon of 0.1 changes each pixel by a tenth of
// the way from black to white, which we barely notice.
const { images, digits } = imagesOf(mnist.test, 0, 1000);
const labels = mnist.test.labels.subarray(0, 1000);
const share = (answers) => answers.reduce((right, answer, row) => right + (answer === labels[row] ? 1 : 0), 0) / answers.length;
console.log("\nAccuracy on 1,000 test images, each pixel moved by epsilon along the loss's gradient:");
/** @type {{ row: number, pixels: ArrayLike<number>, answer: number } | null} */
let shown = null;
for (const epsilon of [0, 0.05, 0.1, 0.15, 0.2]) {
    const [moved, after, before] = await attack.run([images, digits, epsilon]);
    const [was, now] = [await before.data(), await after.data()];
    console.log(`  epsilon ${epsilon.toFixed(2)}: ${(share(now) * 100).toFixed(1)}% right (${(share(was) * 100).toFixed(1)}% before)`);
    if (epsilon === 0.1) {
        // The first image that the network got right before and wrong after: to draw it.
        const row = labels.findIndex((label, k) => was[k] === label && now[k] !== label);
        shown = row === -1 ? null : { row, "pixels": (await moved.data()).slice(row * PIXELS, (row + 1) * PIXELS), "answer": now[row] };
    }
    [moved, after, before].forEach((tensor) => tensor.dispose());
}

// --- Look at one image -----------------------------------------------------------------------

// An image as characters, from blank (0) to full (the largest value).
function drawn(values) {
    const shades = " .:-=+*#%@";
    const largest = Math.max(...values, 1e-12);
    return Array.from({ "length": SIZE }, (_, y) => Array.from({ "length": SIZE }, (_, x) => shades[Math.min(9, Math.floor((values[y * SIZE + x] / largest) * 10))]).join(""));
}

if (shown !== null) {
    const { row, pixels, answer } = shown;
    const original = (await images.data()).slice(row * PIXELS, (row + 1) * PIXELS);
    const one = imagesOf(mnist.test, row, 1);
    using map = await saliency.run([one.images, one.digits]);
    [one.images, one.digits].forEach((tensor) => tensor.dispose());
    const columns = [drawn(original), drawn(pixels), drawn(await map.data())];
    console.log(`\nTest image ${row}: a ${labels[row]}; moved by 0.1, the network answers ${answer}. Where it looks (the saliency map) is on the right.`);
    console.log(["the image".padEnd(SIZE), "moved by 0.1".padEnd(SIZE), "saliency"].join("  "));
    for (let y = 0; y < SIZE; y++) {
        console.log(columns.map((lines) => lines[y]).join("  "));
    }
}

[images, digits].forEach((tensor) => tensor.dispose());
attack.dispose();
saliency.dispose();
await model.dispose();
