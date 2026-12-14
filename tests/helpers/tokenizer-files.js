// The tokenizers of the downloaded vocabularies (datasets/downloads/: gpt2-tokenizer,
// clip-tokenizer, bert-tokenizer), each built from its vocabulary files and from its
// tokenizer.json, and run on texts as the stored ids and Python's are laid out: for the tests of
// tests/datasets/ and tests/reference/, and for writing the fixtures.

import { isDownloaded, load } from "../../datasets/index.mjs";
import gw from "../../src/index.js";

const NAMES = ["gpt2-tokenizer", "clip-tokenizer", "bert-tokenizer"];

/** Why the tokenizers cannot be made (a text for a skip), or false. */
export async function tokenizerFilesMissing() {
    for (const name of NAMES) {
        if (!(await isDownloaded(name))) {
            return `the files of "${name}" are not downloaded (npm run dependency -- ${NAMES.join(" ")})`;
        }
    }
    return false;
}

/**
 * The tokenizers of given files (`{ gpt2, clip, bert }`, each as its loader gives it, `bert`
 * with or without a tokenizer.json): `plain` from the vocabulary files, `parsed` from the
 * tokenizer.json where there is one, else the same with its special tokens.
 */
export function tokenizersOf({ gpt2, clip, bert }) {
    const { BytePair, WordPiece } = gw.data.tokenizers;
    const plain = {
        "gpt2": new BytePair({ "vocabulary": gpt2.vocabulary, "merges": gpt2.merges }),
        "clip": new BytePair({ "vocabulary": clip.vocabulary, "merges": clip.merges, "kind": "clip" }),
        "bert": new WordPiece({ "vocabulary": bert.vocabulary }),
        "cased": new WordPiece({ "vocabulary": bert.vocabulary, "lowercase": false })
    };
    const parsed = {
        "gpt2": gpt2.tokenizer ? new BytePair({ "tokenizer": gpt2.tokenizer }) : plain.gpt2,
        "clip": clip.tokenizer ? new BytePair({ "tokenizer": clip.tokenizer }) : plain.clip,
        "bert": bert.tokenizer ? new WordPiece({ "tokenizer": bert.tokenizer }) : plain.bert
    };
    return { plain, parsed };
}

/** The tokenizers of the downloaded files. */
export async function downloadedTokenizers() {
    const [gpt2, clip, bert] = await Promise.all(NAMES.map((name) => load(name, { "download": false })));
    return tokenizersOf({ gpt2, clip, bert });
}

/**
 * What tokenizers give for texts, as `referenceIds()` lays out Python's: `{ gpt2, clip, bert }`,
 * each `{ plain, parsed }` of ids per text (plain: no special token found or added; parsed: both),
 * and `bert`'s `cased` and `decoded`.
 */
export function idsOf({ plain, parsed }, texts) {
    const ids = (tokenizer, options) => texts.map((text) => Array.from(tokenizer.encode(text, options)));
    const kind = (name) => ({ "plain": ids(plain[name], { "addSpecial": false }), "parsed": ids(parsed[name], { "parseSpecial": true }) });
    const bert = kind("bert");
    return {
        "gpt2": kind("gpt2"),
        "clip": kind("clip"),
        "bert": { ...bert, "cased": ids(plain.cased, { "addSpecial": false }), "decoded": bert.parsed.map((each) => parsed.bert.decode(each, { "skipSpecial": true })) }
    };
}
