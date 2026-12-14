// The tokenizers against the real ones' ids, without their files: for the texts of
// tests/helpers/tokenizer-texts.js, the ids that Python's tokenizers give with GPT-2's, CLIP's and
// BERT's vocabularies (tokenizer-fixtures.js, which holds the excerpt of each vocabulary that
// these texts need, with the real ids). tests/datasets/tokenizers.test.js checks the same ids on
// the whole vocabularies where they are downloaded.

import assert from "node:assert/strict";
import { test } from "node:test";
import { idsOf, tokenizersOf } from "../../helpers/tokenizer-files.js";
import { TEXTS } from "../../helpers/tokenizer-texts.js";
import { BERT, CLIP, GPT2, TEXT_COUNT } from "./tokenizer-fixtures.js";

const tokenizers = tokenizersOf({ "gpt2": GPT2, "clip": CLIP, "bert": BERT });
const EXPECTED = { "gpt2": GPT2, "clip": CLIP, "bert": BERT };

test("the stored ids are those of the texts as they are", () => {
    assert.equal(TEXTS.length, TEXT_COUNT, "the texts changed: write the fixtures again (node tests/helpers/tokenizer-fixtures.mjs)");
});

for (const [name, kinds] of Object.entries(idsOf(tokenizers, TEXTS))) {
    test(`${name}'s tokenizer gives the real one's ids for every text`, () => {
        for (const [kind, each] of Object.entries(kinds)) {
            each.forEach((ids, index) => assert.deepEqual(ids, EXPECTED[name][kind][index], `${kind}: ${JSON.stringify(TEXTS[index])}`));
        }
    });
}

test("GPT-2's ids decode to the text they came from, whole and token by token", () => {
    for (const text of TEXTS) {
        const ids = tokenizers.plain.gpt2.encode(text);
        assert.equal(tokenizers.plain.gpt2.decode(ids), text);
        const stream = tokenizers.plain.gpt2.decoder();
        const pieces = Array.from(ids, (id) => stream.push(id));
        assert.equal(pieces.join("") + stream.flush(), text);
        // No piece ends in the middle of a character: U+FFFD only where the text has it.
        assert.equal(pieces.some((piece) => piece.includes("�")), text.includes("�"), JSON.stringify(text));
    }
});

test("CLIP's ids decode to the cleaned text's words, and fill CLIP's context of 77", () => {
    const { clip } = tokenizers.plain;
    assert.equal(clip.decode(clip.encode("Hello,   World!\nIt's 42"), { "skipSpecial": true }), "hello , world ! it 's 4 2");
    assert.equal(clip.decode(clip.encode("naïve café 日本語 😀"), { "skipSpecial": true }), "naïve café 日本語 😀");
    for (const text of TEXTS) {
        const ids = clip.encode(text, { "length": 77 });
        assert.equal(ids.length, 77);
        assert.equal(ids[0], 49406);
        assert.equal(ids[76], 49407);
        const short = clip.encode(text);
        assert.deepEqual(Array.from(ids.subarray(0, Math.min(76, short.length))), Array.from(short.subarray(0, Math.min(76, short.length))));
    }
});
