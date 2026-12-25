// EfficientNet-B0 as torchvision builds it, ported (models/efficientnet.js), with torchvision's
// published ImageNet weights and a new last layer of 100 scores (PyTorch's initialization, seeded),
// beside torchvision's own on CIFAR-100's images made twice as large (64 x 64, ImageNet's
// normalization): the predictions of 16 test images, one training step of SGD, and 15 steps of
// fine-tuning with AdamW, in float64, float32 and bfloat16 (harness/model-test.js); and the same
// model through PyTorch's ONNX export and gw.model.import(): its predictions, and an export that
// keeps its batch normalizations apart (optimize=False) fine-tuned from inference mode at PyTorch's
// rate, step by step beside PyTorch's (harness/onnx.js). Dropout and stochastic depth at 0, since a
// step that draws cannot be compared.

import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { IMAGENET, imageSamples } from "./harness/images.js";
import { modelTest } from "./harness/model-test.js";
import { efficientnetB0 } from "./models/efficientnet.js";

const BATCH = 32;
// A run of 15 steps: the zoo's heaviest files run side by side within the runner's 10 minutes each.
const STEPS = 15;

await modelTest("EfficientNet-B0 (torchvision's, its published weights) predicts, takes a training step and fine-tunes as PyTorch's, also through ONNX", {
    "needs": ["cifar100", "efficientnet-b0"],
    "spec": {
        "model": "vision.efficientnet_b0",
        "options": { "classes": 100, "weights": fileURLToPath(urlOf("efficientnet-b0", "efficientnet_b0_rwightman-7f5810bc.pth")) },
        "seed": 4,
        "inputs": "images",
        "loss": "crossEntropy",
        "predict": { "x": "predict-x" },
        "step": { "x": "step-x", "y": "step-y", "learningRate": 0.05 },
        "run": { "x": "run-x", "y": "run-y", "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.0003, "epsilon": 1e-8, "weightDecay": 0.01 } }
    },
    "data": async () => {
        const cifar = await load("cifar100", { "download": false });
        const samples = (part, from, to) => imageSamples(part, from, to, IMAGENET, 2);
        return { "predict": samples(cifar.test, 0, 16), "step": samples(cifar.train, 0, BATCH), "run": samples(cifar.train, BATCH, BATCH * (STEPS + 1)) };
    },
    "make": (options, { dtype }) => {
        const { input, output } = efficientnetB0(gw, { "classes": 100, "size": [64, 64], dtype, "dropout": 0 });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    "onnx": true
});
