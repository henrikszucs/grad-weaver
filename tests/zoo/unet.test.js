// A U-Net (Ronneberger et al., 2015) written in torch.nn as its paper describes it (no library of
// PyTorch's has one: python/segmentation.py), ported (models/unet.js), from PyTorch's
// initialization (seeded), segmenting Oxford-IIIT Pets' photos into pet, background and border at
// 64 x 64 (decoded and resized by the PyTorch side's Python, since GradWeaver decodes neither JPEG
// nor PNG: harness/pets.js), trained with cross-entropy per pixel and the Dice loss of the
// probabilities, added (gw.losses.Dice, of the model's second output): the predictions of 8 test
// photos, one training step of SGD, and 20 steps of AdamW, in float64, float32 and bfloat16
// (harness/model-test.js). The training batches start at the list's 200th photo: on its first 8, a
// pre-activation within rounding of a ReLU's or a max pool's decision decides it otherwise on
// "webgpu" in float32 than in float64, and on photos 400 to 407 on "vulkan", which moves the
// decoder's gradient sums by 1e-3 (the zoo's plan, step 7); PyTorch's own float32 runs met none.

import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { CLASSES, petsBatches } from "./harness/pets.js";
import { unet } from "./models/unet.js";

const SIZE = 64;
const BATCH = 8;
const STEPS = 20;
// The first photo of the training batches (see above).
const FIRST = 200;

await modelTest("A U-Net (torch.nn's, as its paper describes it) segments, takes a training step and trains as PyTorch's", {
    "needs": ["oxford-pets"],
    "spec": {
        "model": "segmentation.unet",
        "options": { "classes": CLASSES },
        "seed": 3,
        "inputs": "images",
        "loss": "crossEntropyDice",
        "predict": {},
        "step": { "learningRate": 0.05 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "data": async () => {
        const batches = petsBatches(SIZE, {
            "predict": { "list": "test", "from": 0, "to": 8 },
            "step": { "list": "trainval", "from": FIRST, "to": FIRST + BATCH },
            "run": { "list": "trainval", "from": FIRST + BATCH, "to": FIRST + BATCH * (STEPS + 1) }
        });
        return { "predict": { "x": batches.predict.x }, "step": batches.step, "run": batches.run };
    },
    "make": (options, { dtype }) => {
        const { input, outputs } = unet(gw, { "classes": CLASSES, "size": [SIZE, SIZE], dtype });
        return gw.model.create({ "inputs": [input], outputs, "losses": [new gw.losses.SparseSoftmaxCrossEntropy(), new gw.losses.Dice()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy()
});
