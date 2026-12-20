// a temporal convolutional network (Bai et al., 2018: 6 levels of 32 filters, kernels of 3 steps, dilated 1 to 32; without weight normalization), ported (models/sequences.js), from PyTorch's initialization (seeded),
// forecasting Beijing's PM2.5 an hour ahead from the 200 hours before (harness/series.js): the
// forecasts of 16 windows, one training step of SGD, and 20 steps of AdamW, with the mean squared
// error, in float64, float32 and bfloat16 (harness/model-test.js).

import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { MEASUREMENTS, seriesBatches } from "./harness/series.js";
import { tcn } from "./models/sequences.js";

const STEPS = 200;
const BATCH = 32;
const RUN = 20;

await modelTest("A temporal convolutional network (as its paper describes it) forecasts, takes a training step and trains as PyTorch's", {
    "needs": ["beijing-pm25"],
    "spec": {
        "model": "sequences.tcn",
        "options": { "features": MEASUREMENTS.length, "filters": 32, "levels": 6, "kernel": 3 },
        "seed": 3,
        "inputs": "series",
        "loss": "meanSquaredError",
        "predict": {},
        "step": { "learningRate": 0.05 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "data": () => seriesBatches({ "steps": STEPS, "predict": 16, "batch": BATCH, "run": RUN }),
    "make": (options, { dtype }) => {
        const { input, output } = tcn(gw, { "steps": STEPS, "features": MEASUREMENTS.length, "filters": 32, "levels": 6, "kernel": 3, dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], ...options });
    },
    "loss": () => new gw.losses.MeanSquaredError()
});
