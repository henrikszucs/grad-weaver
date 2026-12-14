// GPT-2 small with its published weights, as examples/nlp/gpt2/ builds and fills it (its
// model.mjs, here on the library's sources), against PyTorch computing the network from the same
// file (tests/helpers/gpt2-reference.js): the scores of the next token after fixed texts within
// float32 precision, the same tokens written when the best is taken each time, and the decoding
// pass (generate()) against predict() on the text as it grows. Skipped where the weights (548 MB)
// or the tokenizer's files are not downloaded (npm run dependency -- gpt2 gpt2-tokenizer; never
// by "all the datasets", and a plain skip under GRADWEAVER_STRICT too), and where no Python has
// torch and safetensors (a failure there, as on CI: strict.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../datasets/files.mjs";
import { isDownloaded, loadGpt2Tokenizer, loadGpt2Weights as weightsFile } from "../../datasets/index.mjs";
import { createGpt2, GPT2, loadGpt2Weights } from "../../examples/nlp/gpt2/model.mjs";
import gw from "../../src/index.js";
import { gpt2Reference } from "../helpers/gpt2-reference.js";
import { findPython } from "../helpers/python.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch", "safetensors"], "pytorch");
const downloaded = await isDownloaded("gpt2") && await isDownloaded("gpt2-tokenizer");
const skip = !downloaded ? "GPT-2's weights or its tokenizer's files are not downloaded (npm run dependency -- gpt2 gpt2-tokenizer)" : problem ?? false;
if (downloaded) {
    requireOnStrict("a Python with PyTorch and safetensors is here", problem);
}

// The texts whose next tokens are compared, the tokens written after each, and the steps of
// the model: enough for the longest text and what is written after it.
const TEXTS = ["Hello, I'm a language model,", "The capital of France is", "In the beginning was the"];
const LENGTH = 20;
const CONTEXT = 32;

// The index of the largest value.
const best = (values) => values.reduce((at, value, index) => (value > values[at] ? index : at), 0);

test("GPT-2 small with its published weights computes what PyTorch computes from them, and writes the same tokens", { skip }, async () => {
    const files = await loadGpt2Tokenizer({ "download": false });
    const tokenizer = new gw.data.tokenizers.BytePair({ "vocabulary": files.vocabulary, "merges": files.merges });
    const rows = TEXTS.map((text) => Array.from(tokenizer.encode(text)));
    const expected = gpt2Reference(PYTHON, fileURLToPath(urlOf("gpt2", "model.safetensors")), rows, LENGTH);

    const model = await createGpt2(gw, { "context": CONTEXT });
    try {
        await loadGpt2Weights(gw, model, (await weightsFile({ "download": false })).safetensors);
        // The scores after the last token of `tokens`, from predict() on the whole context: the
        // steps after the text hold token 0, which a causal model does not look at.
        const scoresAfter = async (tokens) => {
            const padded = new Int32Array(CONTEXT);
            padded.set(tokens);
            const input = new gw.data.Tensor(padded, [1, CONTEXT], { "dtype": "int32" });
            const output = await model.predict(input);
            const values = await output.data();
            input.dispose();
            output.dispose();
            return values.slice((tokens.length - 1) * GPT2.vocabulary, tokens.length * GPT2.vocabulary);
        };
        let largest = 0;
        for (const [index, row] of rows.entries()) {
            const ours = await scoresAfter(row);
            const theirs = expected.scores[index];
            assert.equal(ours.length, theirs.length);
            const difference = ours.reduce((most, value, at) => Math.max(most, Math.abs(value - theirs[at])), 0);
            largest = Math.max(largest, difference);
            // Scores are between -300 and 0 or so; float32 sums in another order differ in
            // their last digits.
            assert.ok(difference < 5e-4, `${JSON.stringify(TEXTS[index])}: the scores differ from PyTorch ${expected.version}'s by ${difference}`);
            assert.equal(best(ours), best(theirs));
        }
        console.log(`GPT-2's scores beside PyTorch ${expected.version}'s: they differ by ${largest.toExponential(1)} at most`);

        // The decoding pass writes what PyTorch writes; and what predict() scores best, text by text.
        for (const [index, row] of rows.entries()) {
            const written = await model.generate(row, { "length": LENGTH, "temperature": 0 });
            assert.deepEqual(written, expected.written[index], JSON.stringify(TEXTS[index]));
        }
        const [first] = rows;
        const written = await model.generate(first, { "length": 8, "temperature": 0 });
        const text = [...first];
        for (const token of written) {
            assert.equal(token, best(await scoresAfter(text)), `after ${text.length} tokens`);
            text.push(token);
        }
        assert.equal(tokenizer.decode(expected.written[0]), " not a programming language. I'm a language model. I'm a language model. I'm a");
    } finally {
        await model.dispose();
    }
});
