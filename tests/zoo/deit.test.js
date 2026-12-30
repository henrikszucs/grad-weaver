// DeiT-tiny as transformers builds it (ViTForImageClassification), ported (models/vit.js), with
// Facebook's published ImageNet weights and a new classifier of 100 scores (PyTorch's
// initialization, seeded), beside transformers' own on CIFAR-100's images made twice as large
// (64 x 64, ImageNet's normalization; the positions' table interpolated to 4 x 4 patches on the
// PyTorch side, as transformers does for another size): the predictions of 16 test images and
// their gradient (ops.predict() in a Computation beside torch.autograd.grad), one training step of SGD (by fit(), and through a loop of one's own, ops.update() in a
// Computation), and 30 steps of fine-tuning with AdamW, in float64, float32 and bfloat16
// (harness/model-test.js). Its class token and positions are ClassToken and PositionEmbedding
// layers, which importWeights() reads at transformers' keys as published. Dropout at 0, since a
// step that draws cannot be compared.

import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { IMAGENET, imageSamples } from "./harness/images.js";
import { modelTest } from "./harness/model-test.js";
import { vit } from "./models/vit.js";

const BATCH = 32;
const STEPS = 30;

await modelTest("DeiT-tiny (transformers' ViT, Facebook's published weights) predicts, takes a training step and fine-tunes as PyTorch's", {
    "needs": ["cifar100", "deit-tiny"],
    "spec": {
        "model": "vision.vit",
        "options": { "classes": 100, "size": 64, "weights": dirname(fileURLToPath(urlOf("deit-tiny", "config.json"))) },
        "seed": 3,
        "inputs": "images",
        "loss": "crossEntropy",
        "predict": { "gradient": true },
        "step": { "learningRate": 0.05, "loop": true },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.0001, "weightDecay": 0.05 } }
    },
    "data": async () => {
        const cifar = await load("cifar100", { "download": false });
        const samples = (part, from, to) => imageSamples(part, from, to, IMAGENET, 2);
        return { "predict": samples(cifar.test, 0, 16), "step": samples(cifar.train, 0, BATCH), "run": samples(cifar.train, BATCH, BATCH * (STEPS + 1)) };
    },
    "make": (options, { dtype }) => {
        const { input, output } = vit(gw, { "classes": 100, "size": [64, 64], dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy()
});
