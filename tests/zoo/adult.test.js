// An MLP of a table (python/tables.py: each categorical column through an embedding of its own,
// joined with the numbers, two ReLU layers of 64), ported (models/tables.js), from PyTorch's
// initialization (seeded), telling from Adult's census rows whose income was above $50,000
// (harness/tables.js): the scores of 64 people, one training step of SGD, and 30 steps of AdamW on
// batches of 256, in float64, float32 and bfloat16 (harness/model-test.js).

import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { adultBatches, NUMBERS } from "./harness/tables.js";
import { tableMlp } from "./models/tables.js";

const BATCH = 256;
const RUN = 30;
const { batches, vocabularies } = await adultBatches({ "predict": 64, "batch": BATCH, "run": RUN });
const SIZES = { "numbers": NUMBERS.length, vocabularies, "size": 8, "hidden": 64, "classes": 2 };

await modelTest("An MLP of a table (torch.nn's) tells Adult's incomes, takes a training step and trains as PyTorch's", {
    "needs": ["adult"],
    "spec": {
        "model": "tables.table_mlp",
        "options": SIZES,
        "seed": 3,
        "inputs": "table",
        "loss": "crossEntropy",
        "predict": {},
        "step": { "learningRate": 0.1 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.0001 } }
    },
    "data": async () => batches,
    "make": (options, { dtype }) => {
        const { inputs, output } = tableMlp(gw, { ...SIZES, dtype });
        return gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy()
});
