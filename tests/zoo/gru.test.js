// a GRU of torch.nn (64 units, its reset after the state's product, as GradWeaver's resetAfter), ported (models/sequences.js), from PyTorch's initialization (seeded),
// forecasting Beijing's PM2.5 an hour ahead from the 200 hours before (harness/series.js): the
// forecasts of 16 windows, one training step of SGD, and 20 steps of AdamW, with the mean squared
// error, in float64, float32 and bfloat16 (harness/model-test.js).

import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { MEASUREMENTS, seriesBatches } from "./harness/series.js";
import { recurrent } from "./models/sequences.js";

const STEPS = 200;
const BATCH = 32;
const RUN = 20;

await modelTest("A GRU (torch.nn's) forecasts, takes a training step and trains as PyTorch's", {
    "needs": ["beijing-pm25"],
    "spec": {
        "model": "sequences.gru",
        "options": { "features": MEASUREMENTS.length, "units": 64 },
        "seed": 3,
        "inputs": "series",
        "loss": "meanSquaredError",
        "predict": {},
        "step": { "learningRate": 0.05 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "data": () => seriesBatches({ "steps": STEPS, "predict": 16, "batch": BATCH, "run": RUN }),
    "make": (options, { dtype }) => {
        const { input, output } = recurrent(gw, { "kind": "GRU", "steps": STEPS, "features": MEASUREMENTS.length, "units": 64, dtype });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], ...options });
    },
    "loss": () => new gw.losses.MeanSquaredError()
});
