// The zoo's networks as its benchmark times them (zoo.mjs, zoo-browser-page.mjs): each the port of
// tests/zoo/models/ with the loss and optimizer its test trains it with, the batch it trains in on
// a GPU and on a CPU, made-up samples (speed does not depend on the values), and the PyTorch side's
// model (tests/zoo/python/) that zoo_reference.py times beside it. Free of Node, so that a page
// imports it. Each step of the zoo's plan adds its network (docs/plans/2026-12-20-model-zoo.md).

import { resnet } from "../../zoo/models/resnet.js";

// Made-up samples' values, a few of each shape made once and taken in turn: steady, of both signs,
// as normalized data is, without the loader's time going into making them.
const POOL = 16;
const pools = new Map();
function madeUp(size) {
    if (!pools.has(size)) {
        pools.set(size, Array.from({ "length": POOL }, (_, sample) => Float32Array.from({ "length": size }, (_, k) => Math.sin((sample * size + k) * 0.37))));
    }
    return pools.get(size);
}

// A made-up image of `shape` and its class, of `classes`, for sample `index`.
const imageSample = (gw, shape, classes) => (index) => ({
    "x": new gw.data.Tensor(madeUp(shape.reduce((a, b) => a * b, 1))[index % POOL], shape),
    "y": new gw.data.Tensor(Int32Array.of(index % classes), [], { "dtype": "int32" })
});

/**
 * Each network: `title`; `batch` and `cpuBatch`, the samples of a step on a GPU and on a CPU;
 * `create(gw, options)`, its model from create()'s options (resources, compile) and `dtype`, its
 * input's; `sample(gw)`, which gives the loader of its made-up samples by index; `pytorch`, what
 * zoo_reference.py builds and feeds (model, options, inputs, shape, classes, optimizer).
 */
export const NETWORKS = {
    "resnet18": {
        "title": "ResNet-18 (torchvision's) on images of 32 x 32, 10 classes",
        "batch": 128,
        "cpuBatch": 32,
        "create": (gw, { dtype = "float32", ...options }) => {
            const { input, output } = resnet(gw, { "classes": 10, "size": [32, 32], dtype });
            return gw.model.create({
                "inputs": [input], "outputs": [output], ...options,
                "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.02, "momentum": 0.9 })
            });
        },
        "sample": (gw) => imageSample(gw, [32, 32, 3], 10),
        "pytorch": { "model": "vision.resnet18", "options": { "classes": 10 }, "inputs": "images", "shape": [32, 32, 3], "classes": 10, "optimizer": { "name": "sgd", "learningRate": 0.02, "momentum": 0.9 } }
    }
};
