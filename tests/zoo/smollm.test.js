// SmolLM-135M as transformers builds it to write text (LlamaForCausalLM: RMS normalization,
// grouped-query attention with rotary positions, SwiGLU, tied embeddings), ported
// (models/llama.js), with Hugging Face's published weights, beside transformers' own on Tiny
// Shakespeare, tokenized by gw.data.tokenizers.BytePair with SmolLM's vocabulary and merges, in
// windows of 32 tokens: the scores of every step of two windows; one training step of SGD on four
// (the changes of its first and last layers, its last normalization and the first 2,048 rows of
// its token embedding, which the output layer shares, compared); 8 steps of fine-tuning with
// AdamW, whose rate rises for 2 steps and falls along half a cosine; 16 tokens written after a
// prompt, the best each time, beside transformers' generate() (parting only at a near-tie:
// harness/agreement.js); and the decoding pass's scores, a token at a time, along the text float64
// wrote. In float32 and bfloat16 (harness/model-test.js; not float64, which a model of token ids
// does not calculate in). Dropout at 0, since a step that draws cannot be compared.

import { readFileSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { languageBatches } from "./harness/texts.js";
import { llama } from "./models/llama.js";

const STEPS = 32;
const BATCH = 4;
const RUN = 8;
// What it writes after: with the 16 tokens written, within the 32 steps.
const PROMPT = "ROMEO:\nBut, soft! what light through yonder window";

// A file of SmolLM's, as text.
const fileOf = (name) => readFileSync(fileURLToPath(urlOf("smollm-135m", name)), "utf8");

await modelTest("SmolLM-135M (transformers' Llama, Hugging Face's published weights) predicts, takes a training step, fine-tunes and writes as PyTorch's", {
    "needs": ["tiny-shakespeare", "smollm-135m"],
    "spec": {
        "model": "text.llama",
        "options": { "weights": dirname(fileURLToPath(urlOf("smollm-135m", "config.json"))) },
        "seed": 5,
        "inputs": "tokens",
        "loss": "crossEntropy",
        "predict": {},
        "step": { "learningRate": 0.01 },
        "run": {
            "batch": BATCH,
            "optimizer": { "name": "adamw", "epsilon": 1e-8, "weightDecay": 0.01, "schedule": { "initialLearningRate": 0, "warmupTarget": 0.0001, "warmupSteps": 2, "decaySteps": RUN - 2 } }
        },
        // 135 million changes of 4 runs in float64 are 4 GB: these are 8 million of them.
        "changes": { "keys": "^model\\.(layers\\.(0|29)\\.|norm|embed_tokens)", "rows": { "model.embed_tokens.weight": 2048 } },
        "generate": { "length": 16 }
    },
    "data": async () => {
        const { text } = await load("tiny-shakespeare", { "download": false });
        const tokenizer = new gw.data.tokenizers.BytePair({ "vocabulary": JSON.parse(fileOf("vocab.json")), "merges": fileOf("merges.txt") });
        return languageBatches((words) => tokenizer.encode(words), text, { "steps": STEPS, "batch": BATCH, "run": RUN, "prompt": PROMPT });
    },
    "make": (options) => {
        const { input, output } = llama(gw, { "steps": STEPS });
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "generation": true, ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    "known": [
        {
            // Each window's first token carries massive activations (the residual stream reaches
            // 3e4 from layer 12 on, where bfloat16's values are 128 apart), which magnify the
            // rounding of the layers before: one draw of it, PyTorch's run, is the yardstick, and
            // ours parts from float64 twice as far at one window's first token (as far at the
            // other's). The normalizations' scales take their gradients mostly from those tokens:
            // 4 to 10 times PyTorch's distance (the plan's step 5).
            "precision": "bfloat16",
            "what": /^a weight's change in the step, model\.(layers\.\d+\.(input|post_attention)_layernorm|norm)\/scale$/,
            "factor": 40,
            "reason": "massive activations magnify bfloat16's rounding"
        }
    ],
    "float64": false
});
