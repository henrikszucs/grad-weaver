// The tokenizers of Python's `tokenizers` package (Hugging Face's, which transformers uses), run on
// the downloaded vocabularies: the ids they give for texts, for the comparison of
// tests/reference/tokenizers.test.js and for writing the stored ids of the unit tests
// (tests/helpers/tokenizer-fixtures.mjs). Each tokenizer is run twice: as its tokenizer.json
// makes it ("parsed": special tokens found in the text, the start and end tokens added), and
// built from the vocabulary files with no added tokens ("plain").

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { DOWNLOADS } from "../../datasets/files.mjs";

const SCRIPT = `import json, sys
import tokenizers
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers
folder, texts = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8"))
gpt2 = Tokenizer(models.BPE.from_file(folder + "gpt2-tokenizer/vocab.json", folder + "gpt2-tokenizer/merges.txt"))
gpt2.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
clip = Tokenizer(models.BPE.from_file(folder + "clip-tokenizer/vocab.json", folder + "clip-tokenizer/merges.txt", end_of_word_suffix="</w>"))
clip.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Replace(Regex("\\\\s+"), " "), normalizers.Lowercase()])
pattern = "<\\\\|startoftext\\\\|>|<\\\\|endoftext\\\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\\\p{L}]+|[\\\\p{N}]|[^\\\\s\\\\p{L}\\\\p{N}]+"
clip.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), "removed", invert=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
def bert(lowercase):
    made = Tokenizer(models.WordPiece.from_file(folder + "bert-tokenizer/vocab.txt", unk_token="[UNK]"))
    made.normalizer = normalizers.BertNormalizer(lowercase=lowercase)
    made.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return made
ids = lambda tokenizer: [tokenizer.encode(text).ids for text in texts]
bert_parsed = Tokenizer.from_file(folder + "bert-tokenizer/tokenizer.json")
bert_ids = ids(bert_parsed)
print(json.dumps({
    "version": tokenizers.__version__,
    "gpt2": {"plain": ids(gpt2), "parsed": ids(Tokenizer.from_file(folder + "gpt2-tokenizer/tokenizer.json"))},
    "clip": {"plain": ids(clip), "parsed": ids(Tokenizer.from_file(folder + "clip-tokenizer/tokenizer.json"))},
    "bert": {"plain": ids(bert(True)), "parsed": bert_ids, "cased": ids(bert(False)), "decoded": [bert_parsed.decode(each) for each in bert_ids]},
}))
`;

/**
 * What Python's tokenizers give for `texts`: `{ version, gpt2, clip, bert }`, each of
 * `{ plain, parsed }`, the ids per text; `bert` also has `cased` (plain, without lowercasing) and
 * `decoded` (the parsed ids as text, without the special tokens).
 */
export function referenceIds(python, texts) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-tokenizers-"));
    try {
        writeFileSync(join(folder, "texts.json"), JSON.stringify(texts));
        const ran = spawnSync(python, ["-c", SCRIPT, fileURLToPath(DOWNLOADS), join(folder, "texts.json")], { "encoding": "utf-8", "maxBuffer": 256 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        return JSON.parse(ran.stdout);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}
