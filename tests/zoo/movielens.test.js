// A two-tower recommender (python/tables.py: a user's embedding and a film's, each through a tower
// of two Linear layers, their dot product the rating's guess), ported (models/tables.js), from
// PyTorch's initialization (seeded), guessing MovieLens 100K's stars (harness/tables.js): the guesses
// of 256 ratings, one training step of SGD, and 30 steps of AdamW on batches of 512, with the mean
// squared error, in float32 and bfloat16 (harness/model-test.js; not float64, which a model of
// integer inputs, the users and films, does not calculate in). MovieLens is downloaded only on
// request (its terms forbid passing it on), so where it is not here, nothing is read and
// modelTest() skips.

import { isDownloaded } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { movielensBatches } from "./harness/tables.js";
import { twoTower } from "./models/tables.js";

const BATCH = 512;
const RUN = 30;
const NONE = { "batches": [], "users": 1, "items": 1 };
const { batches, users, items } = await isDownloaded("movielens-100k") ? await movielensBatches({ "predict": 256, "batch": BATCH, "run": RUN }) : NONE;
const SIZES = { users, items, "size": 32, "hidden": 64, "out": 32 };

await modelTest("A two-tower recommender (torch.nn's) guesses MovieLens' ratings, takes a training step and trains as PyTorch's", {
    "needs": ["movielens-100k"],
    "spec": {
        "model": "tables.two_tower",
        "options": SIZES,
        "seed": 3,
        "inputs": "table",
        "loss": "meanSquaredError",
        "predict": {},
        "step": { "learningRate": 0.01 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "weightDecay": 0.0001 } }
    },
    "data": async () => batches,
    "make": (options) => {
        const { inputs, output } = twoTower(gw, SIZES);
        return gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], ...options });
    },
    "loss": () => new gw.losses.MeanSquaredError(),
    "float64": false
});
