// Super-resolution after ESRGAN (Wang et al., 2018): a network that makes a small photo twice as
// large, trained against a discriminator so that what it adds looks like a photo and not like a
// blur. Shows a generator of residual-in-residual dense blocks, depth-to-space upsampling, a
// relativistic discriminator, several objectives in one phase, and (with --vgg) a perceptual
// loss on a network pretrained in PyTorch, whose weights fill a part of this model.
//
// Run it:  node examples/image/super-resolution/main.mjs
//          node examples/image/super-resolution/main.mjs --vgg path/to/vgg19-dcbb9e9d.pth
//
// The photos are CIFAR-10's (32 x 32), from the repository's datasets/ folder, which
// npm run dependency fills (see datasets/README.md); if it is missing, loadCifar10() downloads it
// (163 MB). The small photos are made from them: each pixel the mean of 2 x 2. It is meant for
// a GPU, where it trains in a few minutes. On the CPU it trains on a small part of the photos,
// to show that it runs. The README says where the VGG file comes from.

import { createReadStream } from "node:fs";
import gw from "gradweaver";
import { loadCifar10 } from "../../../datasets/index.mjs";

const LARGE = 32;
const SMALL = LARGE / 2;
const WIDTH = 32;
const GROWTH = 16;

const vggAt = process.argv.indexOf("--vgg");
const vggFile = vggAt < 0 ? null : process.argv[vggAt + 1];

const cifar = await loadCifar10();
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"${vggFile ? ", with the perceptual loss" : ""}`);

const onCpu = backend === "wasm" || backend === "js";
const trainCount = onCpu ? 1024 : 20000;
const testCount = onCpu ? 64 : 500;
const epochs = onCpu ? 1 : 4;
const batchSize = 16;

// --- The data -------------------------------------------------------------------------------

// A photo with its colours from 0 to 1, and the same photo at half the size.
function largeOf(part, index) {
    return Float32Array.from(part.images.subarray(index * LARGE * LARGE * 3, (index + 1) * LARGE * LARGE * 3), (value) => value / 255);
}

function smallOf(large) {
    const small = new Float32Array(SMALL * SMALL * 3);
    for (let row = 0; row < SMALL; row++) {
        for (let column = 0; column < SMALL; column++) {
            for (let colour = 0; colour < 3; colour++) {
                const at = (y, x) => large[((2 * row + y) * LARGE + 2 * column + x) * 3 + colour];
                small[(row * SMALL + column) * 3 + colour] = (at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4;
            }
        }
    }
    return small;
}

// A sample has two inputs: the small photo for the generator, and the large one, which the
// objectives compare its result with. The objectives need no answer ("y"); the model's metric
// does, since a metric measures an output against a target: the large photo once more.
function makeDataset(part, count, options) {
    const dataset = new gw.data.Dataset(async (index) => {
        const large = largeOf(part, index);
        return { "x": [new gw.data.Tensor(smallOf(large), [SMALL, SMALL, 3]), new gw.data.Tensor(large, [LARGE, LARGE, 3])], "y": [new gw.data.Tensor(large, [LARGE, LARGE, 3])] };
    }, options);
    for (let index = 0; index < count; index++) {
        dataset.add(index);
    }
    return dataset;
}

// --- The generator ----------------------------------------------------------------------------

// x + 0.2 · change: a residual connection whose change is scaled down. Deep networks without
// normalization train more steadily so.
class AddScaled extends gw.layers.Layer {
    call([x, change], ops) {
        return ops.add(x, ops.mul(change, 0.2));
    }
}

let layerCount = 0;
const gConv = (filters, x, activation) => new gw.layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", activation, "name": `gConv${layerCount++}` }).connect(x);

// A dense block: every convolution sees the block's input and the results of all convolutions
// before it (their channels side by side), and the last one's result is added to the input.
function denseBlock(x) {
    const seen = [x];
    for (let index = 0; index < 2; index++) {
        const all = seen.length > 1 ? new gw.layers.Concatenate().connect(...seen) : x;
        seen.push(gConv(GROWTH, all, "leakyRelu"));
    }
    return new AddScaled().connect(x, gConv(WIDTH, new gw.layers.Concatenate().connect(...seen)));
}

// A residual-in-residual dense block: three dense blocks, and a residual connection around
// them all. ESRGAN's generator is 23 of these, without any batch normalization; this one has 3.
function block(x) {
    return new AddScaled().connect(x, denseBlock(denseBlock(denseBlock(x))));
}

// All the blocks work at the small size, which is what makes the network cheap. Only then is
// the picture made larger: a convolution makes four times the channels, and DepthToSpace lays
// each four out as 2 x 2 pixels (the "pixel shuffle").
const small = new gw.layers.Input({ "shape": [SMALL, SMALL, 3] });
const first = gConv(WIDTH, small);
const trunk = new gw.layers.Add().connect(first, gConv(WIDTH, block(block(block(first)))));
const widened = new gw.layers.DepthToSpace({ "blockSize": 2 }).connect(gConv(4 * WIDTH, trunk, "leakyRelu"));
const made = gConv(3, gConv(WIDTH, widened, "leakyRelu"));

// --- The discriminator ------------------------------------------------------------------------

// Convolutions that halve the picture three times, and one score. The same layers score the
// real large photo and the generator's (share()). ESRGAN's has batch normalization after every
// convolution but the first, which shared layers can hold too (each path is then normalized
// with its own batch). In a training as short as this one it made the photos a little less
// close and less sharp (25.4 dB in place of 25.7), so this one has none.
const dLayers = [
    ...[32, 64, 128].map((filters, index) => new gw.layers.Conv2D({ filters, "kernelSize": 4, "strides": 2, "padding": "same", "activation": "leakyRelu", "name": `dConv${index}` })),
    new gw.layers.Flatten(),
    new gw.layers.Dense({ "units": 1, "name": "dScore" })
];
const large = new gw.layers.Input({ "shape": [LARGE, LARGE, 3] });
const scoreOfReal = dLayers.reduce((x, layer) => layer.connect(x), large);
const scoreOfMade = dLayers.reduce((x, layer) => layer.share().connect(x), made);

// --- The objectives ---------------------------------------------------------------------------

// A relativistic discriminator does not ask "is this photo real?" but "is this photo more real
// than the made ones are on average?", and the other way round. The generator then learns
// from the real photos' scores too. softplus(-x) is small where x is high.
const average = (scores, ops) => ops.reduceMean(scores, [0], true);
const perSample = (values, ops) => ops.reshape(values, [gw.ops.BATCH]);

class TellingApart extends gw.layers.Layer {
    call([ofReal, ofMade], ops) {
        const realAhead = ops.sub(ofReal, average(ofMade, ops));
        const madeAhead = ops.sub(ofMade, average(ofReal, ops));
        return perSample(ops.add(ops.softplus(ops.neg(realAhead)), ops.softplus(madeAhead)), ops);
    }
}

class Fooling extends gw.layers.Layer {
    call([ofReal, ofMade], ops) {
        const realAhead = ops.sub(ofReal, average(ofMade, ops));
        const madeAhead = ops.sub(ofMade, average(ofReal, ops));
        return perSample(ops.add(ops.softplus(realAhead), ops.softplus(ops.neg(madeAhead))), ops);
    }
}

// The mean distance between two pictures, or between what a network sees in them.
class Distance extends gw.layers.Layer {
    call([a, b], ops) {
        return ops.reduceMean(ops.abs(ops.sub(a, b)), [1, 2, 3]);
    }
}

const objectives = [new Distance().connect(made, large), new Fooling().connect(scoreOfReal, scoreOfMade)];
// How much each counts, in two stages, as ESRGAN trains: first the generator on the pixels alone
// (the other objectives weigh 0: they are still computed, and reported), then on all of them.
// ESRGAN's second stage has the pixels at 0.01, the discriminator at 0.005 and the perceptual
// loss at 1, after a long first one. After this short one those weights still let the
// discriminator lead, and the photos get worse (the README has the numbers), so here the pixels
// keep the largest weight, and the other two shape what the pixels leave open.
const pixelsAlone = [1, 0];
const together = [1, 0.005];

// --- The perceptual loss ----------------------------------------------------------------------

// Two pictures can differ little pixel by pixel and still look different, and the other way
// round. A network trained to recognise photos (VGG19) sees edges and textures: comparing what
// it sees in the made photo and in the real one asks for the right textures, not the right
// pixels. Its layers are part of this model, frozen, and get their weights from PyTorch's file.
// Its convolutions by their number in PyTorch's module (features.0, features.2, ...) with their
// filters; null is a pooling layer.
const convolution = (at, filters) => ({ at, filters });
const VGG = [convolution(0, 64), convolution(2, 64), null, convolution(5, 128), convolution(7, 128), null, convolution(10, 256), convolution(12, 256), convolution(14, 256), convolution(16, 256)];
if (vggFile) {
    // The colours scaled as VGG was trained on them.
    class Scaled extends gw.layers.Layer {
        call([x], ops) {
            return ops.div(ops.sub(x, ops.constant([0.485, 0.456, 0.406], [1, 1, 1, 3])), ops.constant([0.229, 0.224, 0.225], [1, 1, 1, 3]));
        }
    }
    // Up to the fourth convolution of VGG's third group, before its activation, as ESRGAN takes
    // the features (it goes deeper, to the fifth group; these photos are too small for that).
    const layers = [new Scaled(), ...VGG.map((entry, index) => (entry === null
        ? new gw.layers.MaxPooling2D()
        : new gw.layers.Conv2D({ "filters": entry.filters, "kernelSize": 3, "padding": "same", "activation": index === VGG.length - 1 ? undefined : "relu", "name": `vgg${entry.at}`, "trainable": false })))];
    const seenInReal = layers.reduce((x, layer) => layer.connect(x), large);
    const seenInMade = layers.reduce((x, layer) => layer.share().connect(x), made);
    objectives.push(new Distance().connect(seenInMade, seenInReal));
    pixelsAlone.push(0);
    together.push(0.05);
}

// --- The model --------------------------------------------------------------------------------

// The metric measures the model's output, the enlarged photo, against the real one: PSNR, how
// close the two are pixel by pixel, in decibels (more is closer). fit() reports it with the losses.
const adam = (options = {}) => new gw.optimizers.Adam({ "learningRate": 0.0002, "beta1": 0.9, ...options });
const model = await gw.model.create({
    "inputs": [small, large],
    "outputs": [made],
    "metrics": [new gw.metrics.PSNR()],
    "phases": [
        { "name": "discriminator", "objectives": [new TellingApart().connect(scoreOfReal, scoreOfMade)], "trains": (name) => name.startsWith("d"), "optimizer": adam() },
        { "name": "generator", objectives, "objectiveWeights": pixelsAlone, "trains": (name) => name.startsWith("g"), "optimizer": adam({ "ema": { "decay": 0.999 } }) }
    ],
    "resources": [resource]
});
const summary = model.summary();
console.log(`${summary.parameters} weights, ${summary.trainableParameters} of them trained`);

if (vggFile) {
    // Only the VGG layers are in the file, under the names of PyTorch's modules: "strict": false
    // leaves every other weight of the model as it is, and the file's other weights unread.
    const names = Object.fromEntries(VGG.filter((entry) => entry !== null).map(({ at }) => [`vgg${at}`, `features.${at}`]));
    await model.importWeights(createReadStream(vggFile), { "layout": "pytorch", "strict": false, names });
}

// --- Train ------------------------------------------------------------------------------------

// The weights of a phase's objectives can change while the model lives: setObjectiveWeights()
// names the phase, and the steps after it train with the new weights. Nothing is built again,
// and the optimizers keep their state. The discriminator learns from the start, so that it
// knows the generator's photos when its verdict begins to count.
const start = performance.now();
const data = makeDataset(cifar.train, trainCount, { "batch": batchSize, "shuffle": true });
const firstEpochs = Math.floor(epochs / 2);
const train = (count, before) => model.fit(data, {
    "epochs": count,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const [discriminator, pixels, fooling, seen] = logs.losses.train;
            console.log(`epoch ${before + epoch + 1}: discriminator ${discriminator.toFixed(3)}; generator: pixels ${pixels.toFixed(4)}, fooling ${fooling.toFixed(3)}${seen === undefined ? "" : `, perceptual ${seen.toFixed(3)}`}; PSNR ${logs.metrics.train[0].toFixed(2)} dB (${((performance.now() - start) / 1000).toFixed(1)} s)`);
        }
    }
});
if (firstEpochs > 0) {
    await train(firstEpochs, 0);
}
await model.setObjectiveWeights({ "generator": together });
console.log("From here on with every objective of the generator.");
await train(epochs - firstEpochs, firstEpochs);

// --- Measure ----------------------------------------------------------------------------------

// PSNR again, on test photos, with every colour kept between 0 and 1 as a picture's are.
// The simple way to enlarge, each small pixel as 2 x 2, is the number to beat. A network trained
// for pixels alone would score higher still than this one: the discriminator and the perceptual
// loss trade closeness for sharpness, which a blurry average cannot have.
function psnr(picture, real) {
    let squares = 0;
    for (let i = 0; i < real.length; i++) {
        squares += (Math.min(1, Math.max(0, picture[i])) - real[i]) ** 2;
    }
    return 10 * Math.log10(real.length / squares);
}

// How strong the edges are: the mean difference between neighbours in a row. A blur has less.
function sharpness(picture) {
    let sum = 0;
    for (let i = 3; i < picture.length; i++) {
        sum += Math.abs(picture[i] - picture[i - 3]);
    }
    return sum / picture.length;
}

const smalls = new Float32Array(testCount * SMALL * SMALL * 3);
const reals = new Float32Array(testCount * LARGE * LARGE * 3);
const repeated = new Float32Array(reals.length);
for (let index = 0; index < testCount; index++) {
    const real = largeOf(cifar.test, index);
    const smaller = smallOf(real);
    reals.set(real, index * real.length);
    smalls.set(smaller, index * smaller.length);
    for (let i = 0; i < LARGE * LARGE; i++) {
        const from = (Math.floor(Math.floor(i / LARGE) / 2) * SMALL + Math.floor((i % LARGE) / 2)) * 3;
        repeated.set(smaller.subarray(from, from + 3), index * real.length + i * 3);
    }
}
// predict() takes the inputs the result depends on: the small photos, and null in the place of
// the large ones. The generator draws with its averaged weights (on the CPU, after so few
// steps that the average is still mostly the first weights, with the last ones).
using smallBatch = new gw.data.Tensor(smalls, [testCount, SMALL, SMALL, 3]);
const [output] = await model.predict([smallBatch, null], { "weights": onCpu ? "declared" : "average" });
const enlarged = await output.data();
output.dispose();

console.log(`\nOn ${testCount} test photos:`);
console.log(`  each pixel as 2 x 2: PSNR ${psnr(repeated, reals).toFixed(2)} dB, sharpness ${sharpness(repeated).toFixed(4)}`);
console.log(`  the network:         PSNR ${psnr(enlarged, reals).toFixed(2)} dB, sharpness ${sharpness(enlarged).toFixed(4)}`);
console.log(`  the real photos:                    sharpness ${sharpness(reals).toFixed(4)}`);

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
