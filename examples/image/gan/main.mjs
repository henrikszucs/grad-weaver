// A generative adversarial network (GAN) on the MNIST digits: two networks trained against each
// other. The generator draws digits from random numbers; the discriminator tells drawn digits
// from real ones; each gets better because the other does. Shows a model that trains in phases,
// layers shared by two paths, objectives written as layers, and averaged weights.
//
// Run it:  node examples/image/gan/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). It is meant for a
// GPU, where it trains in a few minutes. On the CPU it trains on a small part of the images, to
// show that it runs: what it draws there is not yet digits.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const NOISE = 64;

const mnist = await loadMnist();

const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 1024 : mnist.train.count;
const epochs = onCpu ? 2 : 8;
const batchSize = onCpu ? 32 : 64;

// --- The data -------------------------------------------------------------------------------

// Random numbers from a seed, so that every run is the same: uniform (mulberry32), and normal
// from two uniform ones (Box-Muller).
let seed = 3;
function uniform() {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const normal = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
const noiseOf = (count) => Float32Array.from({ "length": count * NOISE }, normal);

// A sample has two inputs and no answer: random numbers for the generator, and a real image
// for the discriminator, its pixels from -1 (paper) to 1 (ink). There is nothing to compare an
// output with: what is right is decided by the two networks' objectives.
function makeDataset(count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const pixels = Float32Array.from(mnist.train.images.subarray(index * PIXELS, (index + 1) * PIXELS), (value) => value / 127.5 - 1);
        return { "x": [new gw.data.Tensor(noiseOf(1), [NOISE]), new gw.data.Tensor(pixels, [SIZE, SIZE, 1])] };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- The generator ----------------------------------------------------------------------------

// From 64 random numbers to an image: a Dense layer makes a small picture of 7 x 7 with many
// channels, and two transposed convolutions double its size twice. Its layers' names start with
// "g": that is how its phase finds its weights below.
const noise = new gw.layers.Input({ "shape": [NOISE] });
let drawing = new gw.layers.Dense({ "units": 7 * 7 * 64, "name": "gDense" }).connect(noise);
drawing = new gw.layers.Reshape({ "targetShape": [7, 7, 64] }).connect(drawing);
for (const [index, filters] of [64, 32].entries()) {
    drawing = new gw.layers.BatchNormalization({ "name": `gNorm${index}` }).connect(drawing);
    drawing = new gw.layers.ReLU().connect(drawing);
    drawing = new gw.layers.Conv2DTranspose({ filters, "kernelSize": 4, "strides": 2, "padding": "same", "name": `gUp${index}` }).connect(drawing);
}
drawing = new gw.layers.ReLU().connect(new gw.layers.BatchNormalization({ "name": "gNorm2" }).connect(drawing));
// tanh: pixels from -1 to 1, as the real images are scaled.
const made = new gw.layers.Conv2D({ "filters": 1, "kernelSize": 3, "padding": "same", "activation": "tanh", "name": "gImage" }).connect(drawing);

// --- The discriminator ------------------------------------------------------------------------

// From an image to one score: high for "real", low for "drawn". It looks at two images in every
// step, a real one and the generator's, with the same weights: share() makes a second path
// through a layer. (DCGAN's has batch normalization after its second convolution, which shared
// layers can hold too: each path is then normalized with its own batch. Here it only made the
// discriminator stronger and the pictures no better, so this one has none.) Its layers' names
// start with "d".
const dLayers = [
    new gw.layers.Conv2D({ "filters": 32, "kernelSize": 4, "strides": 2, "padding": "same", "activation": "leakyRelu", "name": "dConv0" }),
    new gw.layers.Conv2D({ "filters": 64, "kernelSize": 4, "strides": 2, "padding": "same", "activation": "leakyRelu", "name": "dConv1" }),
    new gw.layers.Flatten(),
    new gw.layers.Dense({ "units": 1, "name": "dScore" })
];
const real = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
const scoreOfReal = dLayers.reduce((x, layer) => layer.connect(x), real);
const scoreOfMade = dLayers.reduce((x, layer) => layer.share().connect(x), made);

// --- The objectives ---------------------------------------------------------------------------

// An objective is a layer that gives one number per sample, the smaller the better.
// softplus(-score) = -log(sigmoid(score)) is small where the score is high.

// The discriminator wants real images scored high and drawn ones low.
class TellingApart extends gw.layers.Layer {
    call([ofReal, ofMade], ops) {
        return ops.reshape(ops.add(ops.softplus(ops.neg(ofReal)), ops.softplus(ofMade)), [gw.ops.BATCH]);
    }
}

// The generator wants its drawings scored high.
class Fooling extends gw.layers.Layer {
    call([ofMade], ops) {
        return ops.reshape(ops.softplus(ops.neg(ofMade)), [gw.ops.BATCH]);
    }
}

// --- The model --------------------------------------------------------------------------------

// Two phases, run in turn on every batch. `trains` names what a phase changes: the generator's
// objective runs through the discriminator, but only the generator's weights move in its phase.
// Adam with these settings is what GANs are usually trained with (Radford et al., 2015); the
// generator also keeps averages of its weights (ema), which draw steadier pictures.
const adam = (options = {}) => new gw.optimizers.Adam({ "learningRate": 0.0002, "beta1": 0.5, ...options });
const model = await gw.model.create({
    "inputs": [noise, real],
    "outputs": [made],
    "phases": [
        { "name": "discriminator", "objectives": [new TellingApart().connect(scoreOfReal, scoreOfMade)], "trains": (name) => name.startsWith("d"), "optimizer": adam() },
        { "name": "generator", "objectives": [new Fooling().connect(scoreOfMade)], "trains": (name) => name.startsWith("g"), "optimizer": adam({ "ema": { "decay": 0.999 } }) }
    ],
    "resources": [resource]
});

// --- Train ------------------------------------------------------------------------------------

// The two losses do not fall as a classifier's does: when one network gains, the other loses.
// A discriminator near 1.39 (2 · log 2) cannot tell at all; one near 0 has won, and the
// generator learns nothing more. In between, both are learning.
const start = performance.now();
await model.fit(makeDataset(trainCount, { "batch": batchSize, "shuffle": true }), {
    epochs,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const [discriminator, generator] = logs.losses.train;
            console.log(`epoch ${epoch + 1}: discriminator ${discriminator.toFixed(3)}, generator ${generator.toFixed(3)} (${((performance.now() - start) / 1000).toFixed(1)} s)`);
        }
    }
});

// --- Draw -------------------------------------------------------------------------------------

// predict() gives the model's output, the generator's drawing. It takes every model input, so
// the place of the real images, which the drawing does not depend on, gets zeros.
const COUNT = 8;
seed = 99;
using numbers = new gw.data.Tensor(noiseOf(COUNT), [COUNT, NOISE]);
using unused = new gw.data.Tensor(new Float32Array(COUNT * PIXELS), [COUNT, SIZE, SIZE, 1]);
const [drawn] = await model.predict([numbers, unused], { "weights": "average" });
const picture = await drawn.data();
drawn.dispose();

// Darker characters for more ink; each character stands for two pixels, one above the other.
const SHADES = " .:-=+*#%@";
console.log("\nDrawn by the generator from random numbers, with its averaged weights:\n");
for (let row = 0; row < SIZE; row += 2) {
    let line = "";
    for (let index = 0; index < COUNT; index++) {
        for (let column = 0; column < SIZE; column++) {
            const ink = (picture[index * PIXELS + row * SIZE + column] + picture[index * PIXELS + (row + 1) * SIZE + column]) / 4 + 0.5;
            line += SHADES[Math.max(0, Math.min(SHADES.length - 1, Math.floor(ink * SHADES.length)))];
        }
        line += "  ";
    }
    console.log(line);
}

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
