// Fine-tuning a trained network inside another (gw.layers.Nested; step 4 of
// docs/plans/done/2026-12-31-nested-models.md): torchvision's MobileNetV3-Small with its published
// ImageNet weights, through PyTorch's ONNX export, imported and nested, cut at its pooled
// features, under a new last layer of 100 scores (PyTorch's new nn.Linear, seeded), fine-tuned on
// CIFAR-100's images made twice as large (64 x 64, ImageNet's normalization) beside PyTorch's
// network cut the same (python/fine_tuning.py): 30 steps of SGD with momentum with the network
// frozen, and with the whole of it trained in inference mode at a tenth of the rate (at the
// frozen run's, PyTorch's own run in bfloat16 diverges), in float32 and, on the GPUs, in
// bfloat16 (PyTorch's autocast); each step's loss and each weight's change against PyTorch's
// float64 by the zoo's yardstick, every other weight as it was, and no gradient of the frozen
// network in its training step (harness/fine-tuning.js).

import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { isDownloaded, load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { requireOnStrict } from "../helpers/strict.js";
import { requireAgreement, summaryOf } from "./harness/agreement.js";
import { precisionsOn, zooBackends } from "./harness/backends.js";
import { fineTunedOn, fineTuningPyTorch, fineTuningRows, MODES } from "./harness/fine-tuning.js";
import { IMAGENET, imageSamples } from "./harness/images.js";
import { PYTORCH } from "./harness/pytorch.js";

const NEEDS = ["cifar100", "mobilenet-v3-small"];
const BATCH = 32;
const STEPS = 30;
// The first training image, as mobilenet-v3.test.js's (the zoo's plan, step 7: near-ties).
const FIRST = 1000;
const OPTIMIZERS = { "frozen": { "learningRate": 0.01, "momentum": 0.9 }, "whole": { "learningRate": 0.001, "momentum": 0.9 } };

// The precisions compared on `backend`: float32, and bfloat16 on the GPUs (the network's weights
// are an ONNX file's float32).
const precisionsOf = (backend) => precisionsOn(backend).filter((precision) => precision !== "float64");

const missing = [];
for (const name of NEEDS) {
    if (!(await isDownloaded(name))) {
        missing.push(name);
    }
}
if (missing.length === 0) {
    requireOnStrict("a Python with PyTorch, torchvision, transformers and safetensors is here", PYTORCH.problem);
}
const skip = missing.length > 0 ? `not downloaded: ${missing.join(", ")} (npm run dependency -- ${missing.join(" ")})` : PYTORCH.problem ?? false;

test("MobileNetV3-Small's ImageNet network through ONNX, nested and cut at its pooled features under a new last layer, fine-tunes frozen and whole as PyTorch's", { skip }, async (context) => {
    const cifar = await load("cifar100", { "download": false });
    const run = imageSamples(cifar.train, FIRST, FIRST + BATCH * STEPS, IMAGENET, 2);
    const backends = await zooBackends();
    const precisions = [...new Set(backends.filter((each) => !each.skip).flatMap(({ backend }) => precisionsOf(backend)))];
    const pytorch = await fineTuningPyTorch({
        "weights": fileURLToPath(urlOf("mobilenet-v3-small", "mobilenet_v3_small-047dcff4.pth")),
        "classes": 100,
        "seed": 3,
        "inputs": "images",
        "loss": "crossEntropy",
        "run": { "x": "run-x", "y": "run-y", "batch": BATCH },
        "optimizers": Object.fromEntries(MODES.map((mode) => [mode, { "name": "sgd", ...OPTIMIZERS[mode] }])),
        precisions
    }, { "run-x": run.x, "run-y": run.y });
    const { onnx, versions } = pytorch.results;
    if (onnx.kept !== onnx.normalizations) {
        throw new Error(`PyTorch's exporter (torch ${versions.torch}) kept ${onnx.kept} of the network's ${onnx.normalizations} batch normalizations as BatchNormalization nodes with optimize=False: the whole run fine-tunes a file that keeps them apart.`);
    }
    for (const { backend, options, "skip": absent } of backends) {
        await context.test(`on "${backend}"`, { "skip": absent }, async (each) => {
            const resource = await gw.backend.addResource({ backend, options });
            try {
                for (const precision of precisionsOf(backend)) {
                    for (const mode of MODES) {
                        const ours = await fineTunedOn(resource, pytorch, { run, "batch": BATCH, "optimizer": OPTIMIZERS[mode], mode, precision });
                        const rows = fineTuningRows(ours, pytorch, mode, precision);
                        summaryOf(rows).forEach((line) => each.diagnostic(`${precision}, ${mode}: ${line}`));
                        requireAgreement(rows, `MobileNetV3-Small fine-tuned ${mode} in ${precision} on "${backend}"`);
                    }
                }
            } finally {
                await gw.backend.removeResource(resource);
            }
        });
    }
});
