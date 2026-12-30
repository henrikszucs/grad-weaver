// GPT-2 small as transformers builds it to write text (GPT2LMHeadModel), ported (models/gpt2.js),
// with OpenAI's published weights, beside transformers' own on Tiny Shakespeare, tokenized by
// gw.data.tokenizers.BytePair with GPT-2's files, in windows of 32 tokens: the scores of every
// step of two windows; one training step of SGD on four, the whole published model's backward
// pass (the changes of its first and last blocks, its last normalization, its positions' table and
// the first 2,048 rows of its token embedding, which the output layer shares, compared); 8 steps of
// fine-tuning with AdamW, whose rate rises for 2 steps and falls along half a cosine; 16 tokens
// written after a prompt, the best each time and by a beam search of 4 (ended by GPT-2's end of a
// text), beside transformers' generate() (parting only at a near-tie: harness/agreement.js); and
// the decoding pass's scores, a token at a time, along the text float64 wrote. In float32 and bfloat16 (harness/model-test.js; not float64, which a model
// of token ids does not calculate in). Dropout at 0, since a step that draws cannot be compared.

import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { languageBatches } from "./harness/texts.js";
import { gpt2 } from "./models/gpt2.js";

const STEPS = 32;
const BATCH = 4;
const RUN = 8;
// What it writes after: with the 16 tokens written, within the 32 steps.
const PROMPT = "ROMEO:\nBut, soft! what light through yonder window";

await modelTest("GPT-2 small (transformers', OpenAI's published weights) predicts, takes a training step, fine-tunes and writes as PyTorch's", {
    "needs": ["tiny-shakespeare", "gpt2-tokenizer", "gpt2"],
    "spec": {
        "model": "text.gpt2",
        "options": { "weights": fileURLToPath(urlOf("gpt2", "model.safetensors")) },
        "seed": 5,
        "inputs": "tokens",
        "loss": "crossEntropy",
        "predict": {},
        "step": { "learningRate": 0.01 },
        "run": {
            "batch": BATCH,
            "optimizer": { "name": "adamw", "weightDecay": 0.01, "schedule": { "initialLearningRate": 0, "warmupTarget": 0.0001, "warmupSteps": 2, "decaySteps": RUN - 2 } }
        },
        // 124 million changes of 4 runs in float64 are 4 GB: these are 16 million of them.
        "changes": { "keys": "^transformer\\.(h\\.(0|11)\\.|ln_f|wte|wpe)", "rows": { "transformer.wte.weight": 2048 } },
        // <|endoftext|> ends a beam search, as transformers' generate() ends it by default.
        "generate": { "length": 16, "beams": 4, "stop": 50256 }
    },
    "data": async () => {
        const { text } = await load("tiny-shakespeare", { "download": false });
        const { vocabulary, merges } = await load("gpt2-tokenizer", { "download": false });
        const tokenizer = new gw.data.tokenizers.BytePair({ vocabulary, merges });
        return languageBatches((words) => tokenizer.encode(words), text, { "steps": STEPS, "batch": BATCH, "run": RUN, "prompt": PROMPT });
    },
    "make": (options) => {
        const { input, output } = gpt2(gw, { "steps": STEPS });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "generation": true, ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    "float64": false,
    // Its MLP's Conv1D modules, read as they are.
    "conv1d": true
});
