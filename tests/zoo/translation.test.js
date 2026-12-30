// A translator, torch.nn.Transformer with embeddings, learned positions and a head
// (python/translation.py: 2 layers each side, width 64, 4 heads), ported (models/translation.js),
// from PyTorch's initialization (seeded), translating Tatoeba's English sentences into French
// (harness/translation.js), two inputs with padding masks on both sides: the scores of every
// target step of 16 pairs, one training step of SGD, and 30 steps of AdamW, with cross-entropy and
// label smoothing of 0.1, the padding counting no loss, in float32 and bfloat16
// (harness/model-test.js; not float64, which a model of token ids does not calculate in). It also
// writes, created with `generation: { input: target }` (step 13 of the porting plan): ten tokens
// after BOS for the first pair's source, the best each time, beside PyTorch's greedy decoding
// (python/translation.py), and by a beam search of 4 ended by EOS, beside transformers' beam search
// over the model (python/beams.py); and the decoding pass's scores along the text float64 writes. The source
// is held: encoded once, the attentions to it projecting their keys and values once. Dropout at 0. The
// pairs start at the 7,000th short one: on those from the 5,000th, a decision within rounding at
// step 18 of the run went otherwise on "vulkan" in float32 than in float64 (a near-tie, the plan's
// step 7), and on those from the 7,000th and 9,000th none did.

import gw from "../../src/index.js";
import { modelTest } from "./harness/model-test.js";
import { EOS, PAD, translationBatches } from "./harness/translation.js";
import { translator } from "./models/translation.js";

const BATCH = 32;
const RUN = 30;
const { batches, ...sizes } = await translationBatches({ "start": 7000, "predict": 16, "batch": BATCH, "run": RUN });
const SIZES = { ...sizes, "width": 64, "heads": 4, "layers": 2, "feedforward": 128 };
// Cross-entropy with label smoothing, the mean over the steps that are not padding.
const loss = () => new gw.losses.SparseSoftmaxCrossEntropy({ "labelSmoothing": 0.1, "ignoreClass": PAD, "classWeights": new Array(SIZES.targetVocabulary).fill(1) });

await modelTest("A translator (torch.nn.Transformer) scores, takes a training step and trains as PyTorch's", {
    "needs": ["eng-fra"],
    "spec": {
        "model": "translation.translator",
        "options": SIZES,
        "seed": 3,
        "inputs": "tokens",
        "loss": "crossEntropy",
        "ignoreClass": PAD,
        "labelSmoothing": 0.1,
        "predict": {},
        "generate": { "length": 10, "input": 1, "beams": 4, "stop": EOS },
        "step": { "learningRate": 0.1 },
        "run": { "batch": BATCH, "optimizer": { "name": "adamw", "learningRate": 0.001, "weightDecay": 0.0001 } }
    },
    "data": async () => batches,
    "make": (options) => {
        const { inputs, output } = translator(gw, SIZES);
        return gw.model.create({ inputs, "outputs": [output], "losses": [loss()], "generation": { "input": "target" }, ...options });
    },
    loss,
    "float64": false
});
