// A mixture of experts (python/experts.py: a small language model of characters written in
// torch.nn, its layers' feed-forward Mixtral's sparse block of 8 experts, each token routed to its
// best 2), ported (models/experts.js: the routing by topK, argTopK and addAlong), from PyTorch's
// initialization (seeded), on Tiny Shakespeare's characters in windows of 64: the scores of every
// step of two windows; one training step of SGD on four; 8 steps of AdamW; 16 characters written
// after a prompt, the best each time, beside the PyTorch side's write() (parting only at a near-tie:
// harness/agreement.js); and the decoding pass's scores, a character at a time, along the text
// float64 wrote. In float32 and bfloat16 (harness/model-test.js; not float64, which a model of token
// ids does not calculate in). Float32 routes every token as float64 does, on every backend; in
// bfloat16 a token whose second and third experts are nearly tied goes to the other now and then,
// in PyTorch's own runs too (a known case, below).

import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { languageBatches } from "./harness/texts.js";
import { mixture } from "./models/experts.js";

const STEPS = 64;
const BATCH = 4;
const RUN = 8;
// Tiny Shakespeare's characters (65), and the model's sizes.
const MODEL = { "vocabulary": 65, "width": 64, "layers": 2, "heads": 4, "inner": 128, "experts": 8, "best": 2 };
// What it writes after: with the 16 characters written, within the 64 steps.
const PROMPT = "ROMEO:\nBut, soft! what light through";

await modelTest("A mixture of experts (Mixtral's sparse block, in torch.nn) predicts, takes a training step, trains and writes as PyTorch's", {
    "needs": ["tiny-shakespeare"],
    "spec": {
        "model": "experts.mixture",
        "options": { ...MODEL, "steps": STEPS },
        "seed": 11,
        "inputs": "tokens",
        "loss": "crossEntropy",
        "predict": {},
        "step": { "learningRate": 0.05 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.003, "weightDecay": 0.01 } },
        "generate": { "length": 16 }
    },
    "data": async () => {
        const { text } = await load("tiny-shakespeare", { "download": false });
        const characters = [...new Set(text)].sort();
        if (characters.length !== MODEL.vocabulary) {
            throw new Error(`Tiny Shakespeare has ${characters.length} characters, not ${MODEL.vocabulary}.`);
        }
        const ids = new Map(characters.map((character, id) => [character, id]));
        return languageBatches((words) => [...words].map((character) => ids.get(character)), text, { "steps": STEPS, "batch": BATCH, "run": RUN, "prompt": PROMPT });
    },
    "make": (options) => {
        const { input, output } = mixture(gw, { ...MODEL, "steps": STEPS });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "generation": true, ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    "known": [
        {
            // Where bfloat16's rounding decides a token's experts: of the step's 256 tokens, 10 of
            // the first layer and 8 of the second have their second and third experts within 0.7%
            // (bfloat16's values are 0.4 to 0.8% apart). PyTorch's autocast routes 3 of them
            // otherwise than float64 (101 and 157 of the first layer, 146 of the second), ours 2
            // or 3 (38 and 101; on "vulkan" and "cuda" 102 of the second too). Each changes the
            // step of its two experts by about 1/√n of it, n the tokens an expert takes (26 to 96
            // here): 10 to 20%, where the rounding alone moves it by under 1%, 12 to 22 times
            // PyTorch's distance (the porting plan's step 10).
            "precision": "bfloat16",
            "what": /^a weight's change in the step, layers\.\d+\.block_sparse_moe\.experts\.\d+\.w[123]\/kernel$/,
            "factor": 40,
            "reason": "a token routed otherwise where bfloat16's rounding decides"
        }
    ],
    "float64": false
});
