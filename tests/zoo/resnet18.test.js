// ResNet-18 as torchvision builds it, ported (models/resnet.js), beside torchvision's own from the
// same weights (PyTorch's initialization, seeded) on CIFAR-10's images: the predictions of 16 test
// images, one training step of SGD (its loss and every weight's change, batch normalization's
// averages too), and the losses of 30 steps of SGD with momentum; in float64 and float32 on the CPU
// backend and every GPU backend here, and in bfloat16 on the GPUs, by the zoo's yardstick
// (harness/model-test.js).

import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { CIFAR, imageSamples } from "./harness/images.js";
import { modelTest } from "./harness/model-test.js";
import { resnet } from "./models/resnet.js";

const BATCH = 32;
const STEPS = 30;

await modelTest("ResNet-18 (torchvision's) predicts, takes a training step and trains as PyTorch's from the same weights", {
    "needs": ["cifar10"],
    "spec": {
        "model": "vision.resnet18",
        "options": { "classes": 10 },
        "seed": 18,
        "inputs": "images",
        "loss": "crossEntropy",
        "predict": { "x": "predict-x" },
        "step": { "x": "step-x", "y": "step-y", "learningRate": 0.1 },
        "run": { "x": "run-x", "y": "run-y", "batch": BATCH, "optimizer": { "name": "sgd", "learningRate": 0.02, "momentum": 0.9 } }
    },
    "data": async () => {
        const cifar = await load("cifar10", { "download": false });
        return { "predict": imageSamples(cifar.test, 0, 16, CIFAR), "step": imageSamples(cifar.train, 0, BATCH, CIFAR), "run": imageSamples(cifar.train, BATCH, BATCH * (STEPS + 1), CIFAR) };
    },
    "make": (options, { dtype }) => {
        const { input, output } = resnet(gw, { "classes": 10, "size": [32, 32], dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy()
});
