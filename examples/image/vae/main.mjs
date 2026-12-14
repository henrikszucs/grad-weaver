// A variational autoencoder (VAE) on the MNIST digits: a network that learns to describe each
// image with two numbers, and to draw an image from two numbers. Shows a layer that draws
// random numbers, a loss term that a layer adds, a part of a trained network used on its own,
// and new digits that no one wrote.
//
// Run it:  node examples/image/vae/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). It trains in under a
// minute on a GPU, and on the CPU on fewer images.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const LATENT = 2;
const HIDDEN = 256;

const mnist = await loadMnist();

const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 20000 : mnist.train.count;
const testCount = 2000;
const epochs = onCpu ? 6 : 15;

// --- The data -------------------------------------------------------------------------------

// The image is the input and the answer: the network must draw what it was shown. The pixels
// are scaled from 0 to 1, and read as the chance that a pixel has ink.
function pixelsOf(part, index) {
    return Float32Array.from(part.images.subarray(index * PIXELS, (index + 1) * PIXELS), (value) => value / 255);
}

function makeDataset(part, count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const pixels = pixelsOf(part, index);
        return { "x": new gw.data.Tensor(pixels, [PIXELS]), "y": new gw.data.Tensor(pixels, [PIXELS]) };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- The sampling layer -------------------------------------------------------------------

// An autoencoder squeezes an image through a few numbers (the code) and draws it again from
// them. A plain one may put the codes anywhere, with gaps between them where no image was,
// so a code picked at random draws nothing sensible. A variational one fixes that in two ways:
//
// 1. The encoder gives no single code but a region: a mean and a spread for each number. In
//    training the code is drawn at random from that region, so the decoder must draw the image
//    from every code near the mean.
// 2. A second loss term (the Kullback-Leibler divergence) pulls every region towards the same
//    one: mean 0, spread 1. The regions then lie side by side around 0, without gaps.
//
// After training, any code drawn around 0 gives a digit.
class Sampling extends gw.layers.Layer {
    constructor(options = {}) {
        super(options);
        this.weight = options.weight ?? 1;
    }

    // The encoder gives the logarithm of the variance: any number is a valid one, and
    // exp(logVariance / 2) is the spread (the standard deviation).
    call([mean, logVariance], ops, context) {
        if (!context.training) {
            // evaluate() and predict(): the middle of the region.
            return mean;
        }
        // Per sample: -1/2 Σ (1 + logVariance - mean² - variance), 0 where the region is the
        // target (mean 0, variance 1). addLoss() adds its mean over the batch to what training
        // minimises.
        const terms = ops.sub(ops.add(1, logVariance), ops.add(ops.square(mean), ops.exp(logVariance)));
        const divergence = ops.mul(-0.5, ops.reduceSum(terms, [1]));
        context.addLoss(ops.mul(this.weight, ops.reduceMean(divergence)));
        // New random numbers in every step. The code is written as mean + spread · noise, so
        // that the gradient reaches the mean and the spread (the "reparameterization trick").
        const noise = context.randomNormal([gw.ops.BATCH, LATENT]);
        return ops.add(mean, ops.mul(ops.exp(ops.mul(0.5, logVariance)), noise));
    }
}

// --- The network ------------------------------------------------------------------------------

// The decoder's layers, made by a function, because the tutorial builds them twice: inside the
// autoencoder, and after training as a network of their own. The last layer gives a score per
// pixel, without an activation: the loss holds the sigmoid.
function decoder(code) {
    const hidden = new gw.layers.Dense({ "units": HIDDEN, "activation": "relu", "name": "decoderHidden" }).connect(code);
    return new gw.layers.Dense({ "units": PIXELS, "name": "decoderPixels" }).connect(hidden);
}

const input = new gw.layers.Input({ "shape": [PIXELS] });
const encoded = new gw.layers.Dense({ "units": HIDDEN, "activation": "relu" }).connect(input);
const mean = new gw.layers.Dense({ "units": LATENT, "name": "mean" }).connect(encoded);
const logVariance = new gw.layers.Dense({ "units": LATENT, "name": "logVariance" }).connect(encoded);
// BinaryCrossEntropy is a mean over the 784 pixels, so the divergence is divided by them too:
// the two terms then weigh as they do in the textbook's sum over the pixels.
const code = new Sampling({ "weight": 1 / PIXELS }).connect(mean, logVariance);
const drawn = decoder(code);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [drawn],
    "losses": [new gw.losses.BinaryCrossEntropy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
    "resources": [resource]
});

// --- Train ------------------------------------------------------------------------------------

// The loss printed is the reconstruction alone (how well the image is drawn again): the term a
// layer adds is minimised, but not reported.
const start = performance.now();
await model.fit(makeDataset(mnist.train, trainCount, { "batch": 128, "shuffle": true }), {
    epochs,
    "validationData": makeDataset(mnist.test, testCount, { "batch": 1000 }),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const seconds = (performance.now() - start) / 1000;
            console.log(`epoch ${epoch + 1}: reconstruction loss ${logs.losses.train[0].toFixed(4)}, on the test images ${logs.losses.val[0].toFixed(4)} (${seconds.toFixed(1)} s)`);
        }
    }
});

// --- Images as text ---------------------------------------------------------------------------

// Darker characters for more ink; each character stands for two pixels, one above the other.
const SHADES = " .:-=+*#%@";
function showImages(images) {
    for (let row = 0; row < SIZE; row += 2) {
        console.log(images.map((pixels) => {
            let line = "";
            for (let column = 0; column < SIZE; column++) {
                const ink = (pixels[row * SIZE + column] + pixels[(row + 1) * SIZE + column]) / 2;
                line += SHADES[Math.min(SHADES.length - 1, Math.floor(ink * SHADES.length))];
            }
            return line;
        }).join("  "));
    }
}

// Scores to chances of ink.
const sigmoid = (values) => Float32Array.from(values, (value) => 1 / (1 + Math.exp(-value)));

// --- Drawn again ------------------------------------------------------------------------------

// Five test images, and what the network draws from the two numbers it made of each: the
// digit, but not the handwriting. Two numbers hold little; with more (LATENT), the copies get
// sharper and the map below can no longer be shown.
const shown = [0, 1, 2, 3, 4].map((index) => pixelsOf(mnist.test, index));
{
    using batch = new gw.data.Tensor(Float32Array.from(shown.flatMap((pixels) => [...pixels])), [shown.length, PIXELS]);
    using output = await model.predict(batch);
    const values = sigmoid(await output.data());
    console.log("\nTest images:\n");
    showImages(shown);
    console.log("\nDrawn again from two numbers each:\n");
    showImages(shown.map((_, index) => values.subarray(index * PIXELS, (index + 1) * PIXELS)));
}

// --- The decoder on its own -------------------------------------------------------------------

// A layer belongs to one model, so the decoder alone is a second model of new layers with the
// same names, which gets the trained weights: getWeights() reads them by name, and
// setWeights() sets them. It only predicts; create() asks for a loss and an optimizer all the
// same, which are never used.
const codeInput = new gw.layers.Input({ "shape": [LATENT] });
const painter = await gw.model.create({
    "inputs": [codeInput],
    "outputs": [decoder(codeInput)],
    "losses": [new gw.losses.BinaryCrossEntropy()],
    "optimizer": new gw.optimizers.SGD(),
    "resources": [resource]
});
const names = painter.summary().layers.flatMap((layer) => layer.weights.map((weight) => weight.name));
const weights = await model.getWeights({ names });
await painter.setWeights(weights);
for (const tensor of Object.values(weights)) {
    tensor.dispose();
}

// The map of the codes: the decoder's drawing for a grid of codes from -2 to 2 in both
// numbers. Digits that look alike are neighbours, and one turns into the next without a gap.
const STEPS = 7;
const grid = new Float32Array(STEPS * STEPS * LATENT);
for (let row = 0; row < STEPS; row++) {
    for (let column = 0; column < STEPS; column++) {
        grid[(row * STEPS + column) * LATENT] = -2 + 4 * column / (STEPS - 1);
        grid[(row * STEPS + column) * LATENT + 1] = 2 - 4 * row / (STEPS - 1);
    }
}
{
    using codes = new gw.data.Tensor(grid, [STEPS * STEPS, LATENT]);
    using output = await painter.predict(codes);
    const values = sigmoid(await output.data());
    console.log("\nDigits that no one wrote: the decoder's drawings for codes from -2 to 2:\n");
    for (let row = 0; row < STEPS; row++) {
        showImages(Array.from({ "length": STEPS }, (_, column) => values.subarray((row * STEPS + column) * PIXELS, (row * STEPS + column + 1) * PIXELS)));
    }
}

await painter.dispose();
await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
