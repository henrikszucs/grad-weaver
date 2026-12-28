// A diffusion model on the MNIST digits: a network that learns to take noise out of an image,
// and then draws digits no one wrote by starting from pure noise and taking it out step by
// step. Shows a small U-Net, a network that is told how noisy its input is, custom layers,
// noise made by the dataset's loader, averaged weights (ema), and a sampling loop on the device,
// its arithmetic a Computation (gw.ops.Computation).
//
// Run it:  node examples/image/diffusion/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadMnist() downloads it (11 MB). It is meant for a
// GPU, where it trains in a few minutes. On the CPU it trains on a small part of the images, to
// show that it runs: what it draws there is not yet digits.

import gw from "gradweaver";
import { loadMnist } from "../../../datasets/index.mjs";

const SIZE = 28;
const PIXELS = SIZE * SIZE;
const WIDTH = 32;
const TIME = 64;

const mnist = await loadMnist();

const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 1024 : mnist.train.count;
const epochs = onCpu ? 2 : 12;
const batchSize = onCpu ? 32 : 128;
const samplingSteps = onCpu ? 10 : 40;

// --- Noise ------------------------------------------------------------------------------------

// Diffusion mixes an image with noise: at time t = 0 the image is whole, at t = 1 nothing of it
// is left. In between it is  signal(t) · image + noise(t) · noise,  with signal² + noise² = 1,
// so the mix keeps its size (the "cosine schedule").
const signalAt = (t) => Math.cos(t * Math.PI / 2);
const noiseAt = (t) => Math.sin(t * Math.PI / 2);

// Random numbers from a seed, so that every run trains on the same noise: uniform (mulberry32),
// and normal from two uniform ones (Box-Muller).
let seed = 7;
function uniform() {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const normal = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());

// A training sample: an image at a random time, mixed with noise. The network gets the mix and
// the time, and must say what the noise was. A dataset's loader runs every time a sample is
// needed, so each epoch shows every image at another time, with other noise. The pixels are
// scaled to -1 (paper) to 1 (ink), as the noise has a mean of 0 too.
function makeDataset(count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const t = uniform();
        const mixed = new Float32Array(PIXELS);
        const noise = new Float32Array(PIXELS);
        for (let i = 0; i < PIXELS; i++) {
            noise[i] = normal();
            mixed[i] = signalAt(t) * (mnist.train.images[index * PIXELS + i] / 127.5 - 1) + noiseAt(t) * noise[i];
        }
        return {
            "x": [new gw.data.Tensor(mixed, [SIZE, SIZE, 1]), new gw.data.Tensor([t], [1])],
            "y": new gw.data.Tensor(noise, [SIZE, SIZE, 1])
        };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- Custom layers ----------------------------------------------------------------------------

// The time as many numbers: sines and cosines of it at frequencies from slow to fast. One number
// from 0 to 1 tells a network little; these let it tell t = 0.50 from t = 0.52 as easily as
// from t = 0.9 (the "sinusoidal embedding" of Transformers, for a time instead of a position).
class TimeFeatures extends gw.layers.Layer {
    call([t], ops) {
        const half = TIME / 2;
        const frequencies = Array.from({ "length": half }, (_, index) => Math.PI * 1000 ** (index / (half - 1)));
        const angles = ops.mul(t, ops.constant(frequencies, [1, half]));
        return ops.concat([ops.sin(angles), ops.cos(angles)], 1);
    }
}

// Adds one number per channel to every pixel of an image: how a layer in the middle of the
// network is told the time. [batch, channels] becomes [batch, 1, 1, channels], which broadcasts
// over the height and the width.
class AddToChannels extends gw.layers.Layer {
    call([image, perChannel], ops) {
        return ops.add(image, ops.reshape(perChannel, [gw.ops.BATCH, 1, 1, image.shape.at(-1)]));
    }
}

// --- The network ------------------------------------------------------------------------------

const conv = (filters, x, kernelSize = 3, strides = 1) => new gw.layers.Conv2D({ filters, kernelSize, strides, "padding": "same" }).connect(x);
const normed = (x) => new gw.layers.Activation({ "activation": "silu" }).connect(new gw.layers.GroupNormalization({ "groups": 8 }).connect(x));

// A residual block that knows the time: normalization, activation and convolution twice, the
// time added between them, and the input added at the end (through a 1 x 1 convolution where
// the number of channels, `channels`, changes). Group normalization works on each sample alone, which suits
// a network whose batch holds images at very different amounts of noise.
function block(x, channels, time, filters) {
    const first = conv(filters, normed(x));
    const timed = new AddToChannels().connect(first, new gw.layers.Dense({ "units": filters }).connect(time));
    const second = conv(filters, normed(timed));
    const shortcut = channels === filters ? x : conv(filters, x, 1);
    return new gw.layers.Add().connect(shortcut, second);
}

// A U-Net: the image goes down to a quarter of its size in two steps, where the network sees
// whole strokes at once, and up again; on the way up, each size also gets what the way down
// had at that size (the "skip connections"), so that fine detail does not have to squeeze
// through the small middle.
//
//   28 x 28:  block ------------------------------------> block -> noise
//   14 x 14:        block ----------------------> block
//    7 x 7:               block (the middle)
const image = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
const t = new gw.layers.Input({ "shape": [1] });
const time = new gw.layers.Dense({ "units": TIME, "activation": "silu" }).connect(new TimeFeatures().connect(t));

const large = block(conv(WIDTH, image), WIDTH, time, WIDTH);
const medium = block(conv(WIDTH, large, 3, 2), WIDTH, time, 2 * WIDTH);
const middle = block(conv(2 * WIDTH, medium, 3, 2), 2 * WIDTH, time, 2 * WIDTH);
const up = (x) => new gw.layers.Resize({ "scale": 2, "method": "nearest" }).connect(x);
const mediumUp = block(new gw.layers.Concatenate().connect(up(middle), medium), 4 * WIDTH, time, 2 * WIDTH);
const largeUp = block(new gw.layers.Concatenate().connect(up(mediumUp), large), 3 * WIDTH, time, WIDTH);
const noise = conv(1, normed(largeUp));

// The averaged weights (ema): the weights jump about during training, and what a diffusion
// model draws depends on them at every one of its steps. Their running average is steadier,
// and is what the sampling below uses.
const model = await gw.model.create({
    "inputs": [image, t],
    "outputs": [noise],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001, "ema": { "decay": 0.995 } }),
    "resources": [resource]
});
console.log(`${model.summary().parameters} weights`);

// --- Train ------------------------------------------------------------------------------------

// The loss is how far the noise the network names is from the noise that was mixed in. It falls
// fast at first and then slowly: 1 would be a network that knows nothing.
const start = performance.now();
await model.fit(makeDataset(trainCount, { "batch": batchSize, "shuffle": true }), {
    epochs,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(4)} (${((performance.now() - start) / 1000).toFixed(1)} s)`);
        }
    }
});

// --- Draw -------------------------------------------------------------------------------------

// Sampling starts from pure noise and goes back in time. At each step the network names the
// noise in the picture; from that follows what the whole image would be (the picture without
// its noise, kept from -1 to 1), and the picture of a little earlier is that image mixed with
// less of the same noise (DDIM, Song et al., 2020). That arithmetic is a Computation: written with
// the ops that layers use, compiled once into one step that runs where its tensors are, its
// numbers (how much signal and noise there is now and next) given at each run.
const COUNT = 8;
const ddim = new gw.ops.Computation({
    "call": (ops, picture, noise, signalNow, noiseNow, signalNext, noiseNext) => {
        const whole = ops.clip(ops.div(ops.sub(picture, ops.mul(noise, noiseNow)), signalNow), -1, 1);
        return ops.add(ops.mul(whole, signalNext), ops.mul(noise, noiseNext));
    },
    resource
});

// Values on the resource: to() copies a tensor there (on the CPU it stays on the host). A model
// whose inputs are all on its GPU gives its outputs there too, so the loop reads nothing back.
async function onResource(values, shape) {
    using host = new gw.data.Tensor(values, shape);
    // Awaited here, so that `host` is freed once it is copied.
    return await host.to(resource);
}

async function draw(weights) {
    seed = 99;
    let picture = await onResource(Float32Array.from({ "length": COUNT * PIXELS }, normal), [COUNT, SIZE, SIZE, 1]);
    const started = performance.now();
    // From almost 1, where the signal is all but gone, down to 0.
    for (let step = 0; step < samplingSteps; step++) {
        const now = 0.98 * (1 - step / samplingSteps);
        const next = 0.98 * (1 - (step + 1) / samplingSteps);
        const times = await onResource(new Float32Array(COUNT).fill(now), [COUNT, 1]);
        const [named] = await model.predict([picture, times], { weights });
        const following = await ddim.run([picture, named, signalAt(now), noiseAt(now), signalAt(next), noiseAt(next)]);
        [picture, times, named].forEach((tensor) => tensor.dispose());
        picture = following;
    }
    // The one read: it waits for the GPU's work, so the time per step is taken after it.
    const values = await picture.data();
    picture.dispose();
    return { "picture": values, "perStep": (performance.now() - started) / samplingSteps };
}

// Darker characters for more ink; each character stands for two pixels, one above the other.
const SHADES = " .:-=+*#%@";
function show(picture) {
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
}

const averaged = await draw("average");
console.log(`\nDrawn from noise in ${samplingSteps} steps, with the averaged weights (${averaged.perStep.toFixed(1)} ms a step):\n`);
show(averaged.picture);
console.log("\nThe same noise with the last weights of training:\n");
show((await draw("declared")).picture);

ddim.dispose();
await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
