// ConvNeXt-Tiny as torchvision builds it, ported (models/convnext.js), with torchvision's published
// ImageNet weights and a new last layer of 100 scores (PyTorch's initialization, seeded), beside
// torchvision's own on CIFAR-100's images made twice as large (64 x 64, ImageNet's normalization):
// the predictions of 16 test images, one training step of SGD, and 10 steps of fine-tuning with
// AdamW, in float64, float32 and bfloat16 (harness/model-test.js). Its layer scales are a layer of
// the port's own, whose weights the port sets itself (models/own-layers.js). Stochastic depth at
// 0, since a step that draws cannot be compared.

import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { IMAGENET, imageSamples } from "./harness/images.js";
import { modelTest } from "./harness/model-test.js";
import { convnextTiny } from "./models/convnext.js";
import { importWithOwn } from "./models/own-layers.js";

const BATCH = 16;
// A run of 10 steps: the zoo's heaviest files run side by side within the runner's 10 minutes each.
const STEPS = 10;

await modelTest("ConvNeXt-Tiny (torchvision's, its published weights) predicts, takes a training step and fine-tunes as PyTorch's", {
    "needs": ["cifar100", "convnext-tiny"],
    "spec": {
        "model": "vision.convnext_tiny",
        "options": { "classes": 100, "weights": fileURLToPath(urlOf("convnext-tiny", "convnext_tiny-983f1562.pth")) },
        "seed": 3,
        "inputs": "images",
        "loss": "crossEntropy",
        "predict": {},
        "step": { "learningRate": 0.05 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.0001, "epsilon": 1e-8, "weightDecay": 0.05 } }
    },
    "data": async () => {
        const cifar = await load("cifar100", { "download": false });
        const samples = (part, from, to) => imageSamples(part, from, to, IMAGENET, 2);
        return { "predict": samples(cifar.test, 0, 16), "step": samples(cifar.train, 0, BATCH), "run": samples(cifar.train, BATCH, BATCH * (STEPS + 1)) };
    },
    "make": (options, { dtype }) => {
        const { input, output } = convnextTiny(gw, { "classes": 100, "size": [64, 64], dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "load": (model, initial) => importWithOwn(gw, model, initial),
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy()
});
