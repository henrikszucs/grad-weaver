// BERT as transformers builds it to classify a text, ported (models/bert.js), with Google's
// published BERT-Mini (4 layers, width 256, 4 heads) and a new classifier of 2 scores (PyTorch's
// initialization, seeded), beside transformers' own on SMS messages, spam or not, tokenized by
// gw.data.tokenizers.WordPiece with BERT's vocabulary to 32 tokens: the predictions of 16
// messages, one training step of SGD, and 30 steps of fine-tuning with AdamW, whose rate rises
// for 5 steps and falls along half a cosine (CosineDecay), in float32, bfloat16 and float16, float16
// with loss scaling beside PyTorch's autocast and GradScaler (the steps each skipped counted)
// (harness/model-test.js; not float64, which a model of token ids does not calculate in). Dropout
// at 0, since a step that draws cannot be compared.

import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { bertClassifier } from "./models/bert.js";

const STEPS = 32;
const BATCH = 32;
const RUN = 30;
const MINI = { "width": 256, "layers": 4, "heads": 4, "inner": 1024 };

// Messages `from` to `to` as token ids (padded with 0), token types (all 0) and classes (spam 1).
function messages(tokenizer, all, from, to) {
    const ids = new Int32Array((to - from) * STEPS);
    all.slice(from, to).forEach(({ text }, index) => ids.set(tokenizer.encode(text, { "length": STEPS }), index * STEPS));
    const shape = [to - from, STEPS];
    const classes = Int32Array.from(all.slice(from, to), ({ label }) => (label === "spam" ? 1 : 0));
    return { "x": [{ "values": ids, shape }, { "values": new Int32Array(ids.length), shape }], "y": { "values": classes, "shape": [to - from] } };
}

await modelTest("BERT (transformers', Google's published BERT-Mini) predicts, takes a training step and fine-tunes as PyTorch's", {
    "needs": ["sms-spam", "bert-tokenizer", "bert-mini"],
    "spec": {
        "model": "text.bert_classifier",
        "options": { "classes": 2, "weights": dirname(fileURLToPath(urlOf("bert-mini", "config.json"))) },
        "seed": 5,
        "inputs": "tokens",
        "loss": "crossEntropy",
        "predict": {},
        "step": { "learningRate": 0.05 },
        "run": {
            "batch": BATCH,
            "optimizer": { "name": "adamw", "weightDecay": 0.01, "schedule": { "initialLearningRate": 0, "warmupTarget": 0.0001, "warmupSteps": 5, "decaySteps": RUN - 5 } }
        }
    },
    "data": async () => {
        const { messages: all } = await load("sms-spam", { "download": false });
        const tokenizer = new gw.data.tokenizers.WordPiece({ "vocabulary": (await load("bert-tokenizer", { "download": false })).vocabulary });
        const held = all.length - 16;
        return { "predict": messages(tokenizer, all, held, all.length), "step": messages(tokenizer, all, 0, BATCH), "run": messages(tokenizer, all, BATCH, BATCH * (RUN + 1)) };
    },
    "make": (options) => {
        const { inputs, output } = bertClassifier(gw, { "steps": STEPS, ...MINI, "classes": 2 });
        return gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], ...options });
    },
    "loss": () => new gw.losses.SparseSoftmaxCrossEntropy(),
    // Its inputs are token ids: compile.precision "float64" leaves it calculating in float32 (the
    // plan's open question 7). Without batch normalization, its float32 runs stay near float64.
    "float64": false,
    "float16": true
});
