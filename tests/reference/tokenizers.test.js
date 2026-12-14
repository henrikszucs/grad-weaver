// The tokenizers against Python's `tokenizers` (Hugging Face's, which transformers uses), on the
// downloaded vocabularies of GPT-2, CLIP and BERT: the same ids for the fixed texts and for
// thousands of made-up ones, with special tokens found and added and without, and BERT's ids
// decoded to the same text. Skipped where no Python has the package (pip install tokenizers; CI's
// environments lack it: a plain skip), or where the files are not downloaded.

import assert from "node:assert/strict";
import { test } from "node:test";
import { findPython } from "../helpers/python.js";
import { downloadedTokenizers, idsOf, tokenizerFilesMissing } from "../helpers/tokenizer-files.js";
import { referenceIds } from "../helpers/tokenizer-reference.js";
import { madeUpTexts, TEXTS } from "../helpers/tokenizer-texts.js";

const { "python": PYTHON, problem } = findPython(["tokenizers"], "pytorch");
const skip = problem ?? await tokenizerFilesMissing();

test("GPT-2's, CLIP's and BERT's tokenizers give the ids that Python's tokenizers give", { skip }, async () => {
    const texts = [...TEXTS, ...madeUpTexts(4000)];
    const { version, ...expected } = referenceIds(PYTHON, texts);
    const ours = idsOf(await downloadedTokenizers(), texts);
    for (const [name, kinds] of Object.entries(expected)) {
        for (const [kind, each] of Object.entries(kinds)) {
            each.forEach((ids, index) => assert.deepEqual(ours[name][kind][index], ids, `${name}, ${kind}, of tokenizers ${version}: ${JSON.stringify(texts[index])}`));
        }
    }
});
