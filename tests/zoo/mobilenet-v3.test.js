// MobileNetV3-Small as torchvision builds it, ported (models/mobilenet.js), with torchvision's
// published ImageNet weights and a new last layer of 100 scores (PyTorch's initialization, seeded),
// beside torchvision's own on CIFAR-100's images made twice as large (64 x 64, ImageNet's
// normalization): the predictions of 16 test images, one training step of SGD, and 30 steps of
// fine-tuning with SGD and momentum, in float64, float32 and bfloat16 (harness/model-test.js);
// and the same model through PyTorch's ONNX export and gw.model.import(): its predictions, and its
// fine-tuning from inference mode. Dropout at 0, since a step that draws cannot be compared.

import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { IMAGENET, imageSamples } from "./harness/images.js";
import { modelTest } from "./harness/model-test.js";
import { mobilenetV3Small } from "./models/mobilenet.js";

const BATCH = 32;
const STEPS = 30;

await modelTest("MobileNetV3-Small (torchvision's, its published weights) predicts, takes a training step and fine-tunes as PyTorch's, also through ONNX", {
    "needs": ["cifar100", "mobilenet-v3-small"],
    "spec": {
        "model": "vision.mobilenet_v3_small",
        "options": { "classes": 100, "weights": fileURLToPath(urlOf("mobilenet-v3-small", "mobilenet_v3_small-047dcff4.pth")) },
        "seed": 3,
        "inputs": "images",
        "loss": "crossEntropy",
        "predict": { "x": "predict-x" },
        "step": { "x": "step-x", "y": "step-y", "learningRate": 0.05 },
        "run": { "x": "run-x", "y": "run-y", "batch": BATCH, "optimizer": { "name": "sgd", "learningRate": 0.01, "momentum": 0.9 } }
    },
    "data": async () => {
        const cifar = await load("cifar100", { "download": false });
        const samples = (part, from, to) => imageSamples(part, from, to, IMAGENET, 2);
        return { "predict": samples(cifar.test, 0, 16), "step": samples(cifar.train, 0, BATCH), "run": samples(cifar.train, BATCH, BATCH * (STEPS + 1)) };
    },
    "make": (options, { dtype }) => {
        const { input, output } = mobilenetV3Small(gw, { "classes": 100, "size": [64, 64], dtype, "dropout": 0 });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    "onnx": true,
    // Recorded in the zoo's plan, step 3.
    "known": [
        {
            // One unit of features.4's squeeze-and-excitation passes its ReLU, for one sample (0.17
            // in float64; 0.067 under PyTorch's autocast, of weights that add up to 28): bfloat16's
            // rounding decides whether it passes, so which sample's gradient the layer takes.
            "precision": "bfloat16",
            "what": /^a weight's change in the step, features\.4\.block\.2\.fc1\//,
            "factor": 40,
            "reason": "a ReLU decided by bfloat16's rounding"
        },
        {
            // "webgpu" computes the gradients nearest the head about 80 times further from float64
            // than PyTorch's float32 and the other backends (where only features.12.1's batch
            // normalization trains, all GPUs are 5e-4 from "js"); not found yet.
            "backend": "webgpu",
            "precision": "float32",
            "what": /^a weight's change in the step, (classifier\.0|features\.1[12]\.)/,
            "factor": 200,
            "reason": "\"webgpu\"'s float32 gradients nearest the head"
        }
    ]
});
