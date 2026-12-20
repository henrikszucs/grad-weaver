// DDPM's U-Net (Ho et al., 2020; python/diffusion.py, as its paper's code builds it, smaller: 32
// channels, levels of 1, 2 and 2 times them, a ResNet block each, attention at 16 x 16, groups of 8)
// ported (models/ddpm.js), from PyTorch's initialization (seeded), learning to tell the noise in
// CIFAR-10's images noised to random timesteps of DDPM's schedule (harness/diffusion.js: the noise
// and timesteps drawn from a seed, the same for both sides): the noise it tells in 8 images, one
// training step of SGD, and 20 steps of AdamW, with the mean squared error, in float64, float32
// and bfloat16 (harness/model-test.js). Group normalization, a sinusoidal time embedding and
// attention at 16 x 16. Dropout at 0.

import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { noisedSamples } from "./harness/diffusion.js";
import { modelTest } from "./harness/model-test.js";
import { ddpmUnet } from "./models/ddpm.js";

const BATCH = 16;
const RUN = 20;
const SIZES = { "ch": 32, "mults": [1, 2, 2], "blocks": 1, "attention": [16], "resolution": 32, "groups": 8 };

await modelTest("DDPM's U-Net (as its paper's code builds it) tells the noise, takes a training step and trains as PyTorch's", {
    "needs": ["cifar10"],
    "spec": {
        "model": "diffusion.ddpm_unet",
        "options": SIZES,
        "seed": 3,
        "inputs": "images-and-steps",
        "loss": "meanSquaredError",
        "predict": {},
        "step": { "learningRate": 0.1 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.0002, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "data": async () => {
        const cifar = await load("cifar10", { "download": false });
        return { "predict": { "x": noisedSamples(cifar.test, 0, 8, 11).x }, "step": noisedSamples(cifar.train, 0, BATCH, 12), "run": noisedSamples(cifar.train, BATCH, BATCH * (RUN + 1), 13) };
    },
    "make": (options, { dtype }) => {
        const { inputs, output } = ddpmUnet(gw, { ...SIZES, dtype });
        return gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], ...options });
    },
    "loss": () => new gw.losses.MeanSquaredError()
});
