// ResNet-18 as torchvision builds it, ported (models/resnet.js), beside torchvision's own from the
// same weights (PyTorch's initialization, seeded) on CIFAR-10's images: the predictions of 16 test
// images, one training step of SGD (its loss and every weight's change, batch normalization's
// averages too), and the losses of 30 steps of SGD with momentum, in float32 on the CPU backend and
// every GPU backend here, and in bfloat16 on the GPUs (`compile.precision`, beside PyTorch's
// autocast), by the zoo's yardstick (harness/agreement.js). Skipped where CIFAR-10 is not downloaded (a plain
// skip), or where no Python has torch, torchvision and safetensors (a failure under
// GRADWEAVER_STRICT, as for tests/reference/).

import { test } from "node:test";
import { isDownloaded, load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { requireOnStrict } from "../helpers/strict.js";
import { summaryOf, requireAgreement } from "./harness/agreement.js";
import { precisionsOf, precisionsOn, zooBackends } from "./harness/backends.js";
import { compareWithPyTorch, pytorchChanges } from "./harness/compare.js";
import { PYTORCH, runPyTorch } from "./harness/pytorch.js";
import { runOn } from "./harness/runs.js";
import { resnet } from "./models/resnet.js";

const downloaded = await isDownloaded("cifar10");
const skip = !downloaded ? "CIFAR-10 is not downloaded (npm run dependency -- cifar10)" : PYTORCH.problem ?? false;
if (downloaded) {
    requireOnStrict("a Python with PyTorch, torchvision and safetensors is here", PYTORCH.problem);
}

// CIFAR-10's mean and deviation of each colour, as its training scripts normalize it.
const MEAN = [0.4914, 0.4822, 0.4465];
const DEVIATION = [0.2470, 0.2435, 0.2616];

// The images `from` to `to` of a part of CIFAR-10, normalized, and their classes: { x, y }.
function samples(part, from, to) {
    const size = 32 * 32 * 3;
    const values = new Float32Array((to - from) * size);
    for (let index = 0; index < values.length; index++) {
        const colour = index % 3;
        values[index] = (part.images[from * size + index] / 255 - MEAN[colour]) / DEVIATION[colour];
    }
    return { "x": { values, "shape": [to - from, 32, 32, 3] }, "y": { "values": Int32Array.from(part.labels.slice(from, to)), "shape": [to - from] } };
}

const BATCH = 32;
const STEPS = 30;

// What the PyTorch side runs (python/zoo.py).
const SPEC = {
    "model": "vision.resnet18",
    "options": { "classes": 10 },
    "seed": 18,
    "inputs": "images",
    "loss": "crossEntropy",
    "predict": { "x": "predict-x" },
    "step": { "x": "step-x", "y": "step-y", "learningRate": 0.1 },
    "run": { "x": "run-x", "y": "run-y", "batch": BATCH, "optimizer": { "name": "sgd", "learningRate": 0.02, "momentum": 0.9 } }
};

test("ResNet-18 (torchvision's) predicts, takes a training step and trains as PyTorch's from the same weights", { skip }, async (context) => {
    const cifar = await load("cifar10", { "download": false });
    const data = { "predict": samples(cifar.test, 0, 16), "step": samples(cifar.train, 0, BATCH), "run": samples(cifar.train, BATCH, BATCH * (STEPS + 1)) };
    const arrays = { "predict-x": data.predict.x, "step-x": data.step.x, "step-y": data.step.y, "run-x": data.run.x, "run-y": data.run.y };
    const backends = await zooBackends();
    const pytorch = runPyTorch({ ...SPEC, "precisions": precisionsOf(backends) }, arrays);
    const changes = await pytorchChanges(pytorch);
    const make = (options, { dtype }) => {
        const { input, output } = resnet(gw, { "classes": 10, "size": [32, 32], dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    };
    for (const { backend, options, skip: missing } of backends) {
        await context.test(`on "${backend}"`, { "skip": missing }, async (each) => {
            const resource = await gw.backend.addResource({ backend, options });
            try {
                for (const precision of precisionsOn(backend)) {
                    const ours = await runOn(resource, { make, "initial": pytorch.initial, data, "spec": SPEC, precision });
                    const rows = compareWithPyTorch(ours, pytorch, changes, precision);
                    summaryOf(rows).forEach((line) => each.diagnostic(`${precision}: ${line}`));
                    requireAgreement(rows, `ResNet-18 in ${precision} on "${backend}"`);
                }
            } finally {
                await gw.backend.removeResource(resource);
            }
        });
    }
});
