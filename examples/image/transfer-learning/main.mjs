// Transfer learning: a network trained on some classes, reused for others. A convolutional network
// learns five of CIFAR-10's classes (airplane, automobile, bird, cat, deer) and is saved and
// imported again, as a network trained elsewhere would be. A new model holds it (gw.layers.Nested)
// up to its convolutions, frozen, under a new last layer for the other five classes (dog, frog,
// horse, ship, truck), which learns from only 50 photos of each. That model is then nested in
// turn, with every weight trained at a tenth of the rate (fine-tuning). Beside them, the same
// network learns the new classes from scratch on those 250 photos. Each prints its accuracy on the
// test photos of the new classes.
//
// Run it:  node examples/image/transfer-learning/main.mjs
//
// The dataset comes from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if it is missing, loadCifar10() downloads it (162 MB). On a GPU the first
// network learns from all 25,000 photos of its classes; on the CPU, which is much slower, from
// 6,000 of them, and the rest is smaller too (sizes, below).

import gw from "gradweaver";
import { loadCifar10 } from "../../../datasets/index.mjs";

const SIZE = 32;
const VALUES = SIZE * SIZE * 3;
// The classes the first network learns, and those the new models learn: CIFAR-10's numbers.
const OLD = [0, 1, 2, 3, 4];
const NEW = [5, 6, 7, 8, 9];
// The training photos of each new class.
const SHOTS = 50;

const cifar = await loadCifar10();
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
const onCpu = backend === "wasm" || backend === "js";
console.log(`Training on "${backend}"`);

// On the CPU the first network learns from fewer photos for fewer epochs, the models after it
// train for fewer epochs (by then each has learned about what it can from 250 photos), and each is
// measured on 1,000 test photos of its classes, of 5,000.
const sizes = onCpu
    ? { "oldPhotos": 6000, "oldEpochs": 2, "tuneEpochs": 10, "scratchEpochs": 15, "testPhotos": 1000 }
    : { "oldPhotos": 25000, "oldEpochs": 5, "tuneEpochs": 20, "scratchEpochs": 30, "testPhotos": 5000 };

// The first `count` photos of a part whose class is one of `classes`: their indices.
function indicesOf(part, classes, count = part.count) {
    const indices = [];
    for (let index = 0; index < part.count && indices.length < count; index++) {
        if (classes.includes(part.labels[index])) {
            indices.push(index);
        }
    }
    return indices;
}

// A dataset of a part's photos at `indices` [32, 32, 3], values from 0 to 1, each labelled with its
// class's place in `classes` (0 to 4), as the loss SparseSoftmaxCrossEntropy takes it.
function datasetOf(part, indices, classes, shuffle = false) {
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Float32Array.from(part.images.subarray(index * VALUES, (index + 1) * VALUES), (value) => value / 255), [SIZE, SIZE, 3]),
        "y": new gw.data.Tensor(Int32Array.of(classes.indexOf(part.labels[index])), [], { "dtype": "int32" })
    }), { "batch": 32, shuffle, "seed": 1 });
    dataset.add(...indices);
    return dataset;
}

// What every model here is created with: its loss, its accuracy, an Adam of `learningRate`.
const settings = (learningRate) => ({
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.SparseCategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ learningRate }),
    "resources": [resource]
});

// The network: two pairs of convolutions, each pair followed by pooling, then 128 features and a
// score for each of 5 classes. Its layers have names, by which a model that holds it says where to
// cut it.
function network() {
    const convolution = (name, filters) => new gw.layers.Conv2D({ name, filters, "kernelSize": 3, "padding": "same", "activation": "relu" });
    const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 3] });
    let x = convolution("conv1", 32).connect(input);
    x = convolution("conv2", 32).connect(x);
    x = new gw.layers.MaxPooling2D({ "name": "pool1" }).connect(x);
    x = convolution("conv3", 64).connect(x);
    x = convolution("conv4", 64).connect(x);
    x = new gw.layers.MaxPooling2D({ "name": "pool2" }).connect(x);
    x = new gw.layers.Flatten({ "name": "flatten" }).connect(x);
    const features = new gw.layers.Dense({ "name": "features", "units": 128, "activation": "relu" }).connect(x);
    const scores = new gw.layers.Dense({ "name": "scores", "units": 5 }).connect(features);
    return { "inputs": [input], "outputs": [scores] };
}

const newTraining = datasetOf(cifar.train, NEW.flatMap((label) => indicesOf(cifar.train, [label], SHOTS)), NEW, true);
const newTest = datasetOf(cifar.test, indicesOf(cifar.test, NEW, sizes.testPhotos), NEW);
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const accuracyOf = async (model, dataset = newTest) => percent((await model.evaluate(dataset)).metrics[0]);
const seconds = (since) => `${((performance.now() - since) / 1000).toFixed(1)} s`;

// --- A network trained elsewhere ---------------------------------------------------------------

// It learns the old classes, and is saved: a file, as one downloads a trained network.
let since = performance.now();
const trained = await gw.model.create({ ...network(), ...settings(0.001) });
await trained.fit(datasetOf(cifar.train, indicesOf(cifar.train, OLD, sizes.oldPhotos), OLD, true), { "epochs": sizes.oldEpochs });
const oldAccuracy = await accuracyOf(trained, datasetOf(cifar.test, indicesOf(cifar.test, OLD, sizes.testPhotos), OLD));
console.log(`\nThe network learns airplanes, automobiles, birds, cats and deer from ${sizes.oldPhotos.toLocaleString("en-US")} photos in ${seconds(since)}: right on ${oldAccuracy} of their test photos`);
const chunks = [];
await trained.export((chunk) => {
    chunks.push(chunk);
});
await trained.dispose();
const file = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
chunks.reduce((offset, chunk) => (file.set(chunk, offset), offset + chunk.length), 0);

// --- Its convolutions, frozen, under a new last layer -------------------------------------------

// gw.model.import() reads it back. A Nested layer holds it in a new model: `outputs` cuts it after
// its layer "flatten" (as its summary() names the layers), which keeps its convolutions, the edges,
// textures and shapes they find, and leaves out the two layers that tell the old classes apart;
// `trainable: false` freezes its weights. The new model's last layer scores the new classes, and
// only it learns, from 250 photos.
const imported = await gw.model.import(file);
const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 3] });
const features = new gw.layers.Nested({ "name": "network", "model": imported, "outputs": ["flatten"], "trainable": false }).connect(input);
const head = new gw.layers.Dense({ "name": "head", "units": 5 }).connect(features);
const transferred = await gw.model.create({ "inputs": [input], "outputs": [head], ...settings(0.001) });
since = performance.now();
await transferred.fit(newTraining, { "epochs": 5 });
console.log(`\nIts convolutions, frozen, under a new last layer that learns dogs, frogs, horses, ships and trucks from ${NEW.length * SHOTS} photos (${seconds(since)}):`);
console.log(`  right on ${await accuracyOf(transferred)} of their test photos`);

// --- The whole of it fine-tuned ---------------------------------------------------------------

// The model is nested in turn, every weight it holds trained (`trainable: true`, the default),
// the convolutions that the first model froze too, at a tenth of the rate, so that they move only
// a little toward the new classes.
const input2 = new gw.layers.Input({ "shape": [SIZE, SIZE, 3] });
const whole = new gw.layers.Nested({ "name": "transferred", "model": transferred }).connect(input2);
const fineTuned = await gw.model.create({ "inputs": [input2], "outputs": [whole], ...settings(0.0001) });
since = performance.now();
await fineTuned.fit(newTraining, { "epochs": sizes.tuneEpochs });
console.log(`\nThen every weight fine-tuned at a tenth of the rate (${seconds(since)}):`);
console.log(`  right on ${await accuracyOf(fineTuned)} of their test photos`);

// --- From scratch ------------------------------------------------------------------------------

// The same network, its weights drawn anew, learns the new classes from the same 250 photos.
const scratch = await gw.model.create({ ...network(), ...settings(0.001) });
since = performance.now();
await scratch.fit(newTraining, { "epochs": sizes.scratchEpochs });
console.log(`\nThe same network from scratch, on the same ${NEW.length * SHOTS} photos (${seconds(since)}):`);
console.log(`  right on ${await accuracyOf(scratch)} of their test photos`);

await Promise.all([imported.dispose(), transferred.dispose(), fineTuned.dispose(), scratch.dispose()]);
