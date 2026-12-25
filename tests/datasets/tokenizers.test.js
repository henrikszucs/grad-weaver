// The tokenizers on the downloaded vocabularies of GPT-2, CLIP and BERT (datasets/downloads/:
// gpt2-tokenizer, clip-tokenizer, bert-tokenizer): from the vocabulary files and from each
// tokenizer.json, the ids that Python's tokenizers give for the texts of
// tests/helpers/tokenizer-texts.js (stored in tests/unit/model/tokenizer-fixtures.js), and a
// megabyte of text there and back. Skipped where the files are not downloaded
// (npm run dependency -- gpt2-tokenizer clip-tokenizer bert-tokenizer).

import assert from "node:assert/strict";
import { test } from "node:test";
import { isDownloaded, load } from "../../datasets/index.mjs";
import { downloadedTokenizers, idsOf, tokenizerFilesMissing } from "../helpers/tokenizer-files.js";
import { TEXTS } from "../helpers/tokenizer-texts.js";
import { BERT, CLIP, GPT2 } from "../unit/model/tokenizer-fixtures.js";

// Both found before the tests are registered: one registered after an await at the top level that
// outlasts the tests before it is dropped (datasets.test.js says why).
const skip = await tokenizerFilesMissing();
const noText = skip || (await isDownloaded("tiny-shakespeare") ? false : "the dataset \"tiny-shakespeare\" is not downloaded (npm run dependency -- tiny-shakespeare)");
const EXPECTED = { "gpt2": GPT2, "clip": CLIP, "bert": BERT };

test("the whole vocabularies give the stored ids, from their files and from their tokenizer.json", { skip }, async () => {
    const tokenizers = await downloadedTokenizers();
    assert.deepEqual([tokenizers.plain.gpt2.size, tokenizers.plain.clip.size, tokenizers.plain.bert.size], [50257, 49408, 30522]);
    assert.deepEqual([tokenizers.parsed.gpt2.size, tokenizers.parsed.clip.size, tokenizers.parsed.bert.size], [50257, 49408, 30522]);
    for (const [name, kinds] of Object.entries(idsOf(tokenizers, TEXTS))) {
        for (const [kind, each] of Object.entries(kinds)) {
            each.forEach((ids, index) => assert.deepEqual(ids, EXPECTED[name][kind][index], `${name}, ${kind}: ${JSON.stringify(TEXTS[index])}`));
        }
    }
});

test("GPT-2's tokenizer encodes a megabyte of plays and decodes it back", { "skip": noText }, async () => {
    const { text } = await load("tiny-shakespeare", { "download": false });
    const { gpt2 } = (await downloadedTokenizers()).plain;
    const ids = gpt2.encode(text);
    // As GPT-2's own encoder counts them (nanoGPT's data/shakespeare/prepare.py: 301,966 and 36,059 tokens).
    assert.equal(ids.length, 338025);
    assert.equal(gpt2.decode(ids), text);
});
