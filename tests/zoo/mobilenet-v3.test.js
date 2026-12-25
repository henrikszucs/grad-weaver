// MobileNetV3-Small as torchvision builds it, ported (models/mobilenet.js), with torchvision's
// published ImageNet weights and a new last layer of 100 scores (PyTorch's initialization, seeded),
// beside torchvision's own on CIFAR-100's images made twice as large (64 x 64, ImageNet's
// normalization): the predictions of 16 test images, one training step of SGD, and 30 steps of
// fine-tuning with SGD and momentum, in float64, float32 and bfloat16 (harness/model-test.js);
// and the same model through PyTorch's ONNX export and gw.model.import(): its predictions, and an
// export that keeps its batch normalizations apart (optimize=False) fine-tuned from inference mode
// at PyTorch's rate, step by step beside PyTorch's (harness/onnx.js). Dropout at 0, since a step
// that draws cannot be compared. The training images start at CIFAR-100's 1000th: on its first, a
// pre-activation within rounding of a decision (a ReLU's, the head's) decided it otherwise on
// "webgpu" in float32, and on every GPU in bfloat16, than in float64 (the zoo's plan, step 7:
// near-ties).

import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { IMAGENET, imageSamples } from "./harness/images.js";
import { modelTest } from "./harness/model-test.js";
import { mobilenetV3Small } from "./models/mobilenet.js";

const BATCH = 32;
const STEPS = 30;
// The first training image of the step and the run: see the plan's step 7 (near-ties).
const FIRST = 1000;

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
        return { "predict": samples(cifar.test, 0, 16), "step": samples(cifar.train, FIRST, FIRST + BATCH), "run": samples(cifar.train, FIRST + BATCH, FIRST + BATCH * (STEPS + 1)) };
    },
    "make": (options, { dtype }) => {
        const { input, output } = mobilenetV3Small(gw, { "classes": 100, "size": [64, 64], dtype, "dropout": 0 });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    "onnx": true
});
