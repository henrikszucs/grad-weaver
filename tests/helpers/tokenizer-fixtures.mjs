// Writes tests/unit/model/tokenizer-fixtures.js: the ids that Python's tokenizers give for the
// texts of tokenizer-texts.js, and of each real vocabulary the excerpt that those texts need, so
// that the unit tests pin the real ids without a download. Run it by hand after a change of the
// texts, with the vocabularies downloaded and a Python that has `tokenizers`:
//
//     npm run dependency -- gpt2-tokenizer clip-tokenizer bert-tokenizer
//     node tests/helpers/tokenizer-fixtures.mjs            (GRADWEAVER_PYTHON names the Python)
//
// An excerpt gives the same ids as the whole vocabulary for these texts: of a merges file it
// keeps every pair that is ever a neighbouring pair while a word of the texts is merged (the
// others are never looked at, and the order of those kept stays), of BERT's vocabulary every
// token that is a part of a word of the texts. The script checks it before it writes.

import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { load } from "../../datasets/index.mjs";
import { basicWords } from "../../src/data/tokenizers/basic.js";
import { BYTE_CHARACTERS, utf8 } from "../../src/data/tokenizers/bytes.js";
import { readMerges } from "../../src/data/tokenizers/merges.js";
import { KINDS } from "../../src/data/tokenizers/words.js";
import { findPython } from "./python.js";
import { idsOf, tokenizerFilesMissing, tokenizersOf } from "./tokenizer-files.js";
import { referenceIds } from "./tokenizer-reference.js";
import { TEXTS } from "./tokenizer-texts.js";

const SPECIAL = ["<|endoftext|>", "<|startoftext|>", "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];

// Each text whole, and its pieces between special tokens: what is cut into words either way.
const pieces = TEXTS.flatMap((text) => [text, ...SPECIAL.reduce((parts, token) => parts.flatMap((part) => part.split(token)), [text])]);

// The tokens of `vocabulary` among `tokens`, with their ids.
const excerpt = (vocabulary, tokens) => Object.fromEntries([...new Set(tokens)].filter((token) => Object.hasOwn(vocabulary, token)).map((token) => [token, vocabulary[token]]));

// A byte-pair tokenizer's excerpt: { vocabulary, merges }. Each word is merged the plain way, and
// every listed pair seen on the way is kept.
function bytePairExcerpt({ vocabulary, merges }, kind) {
    const pairs = readMerges(merges);
    const ranks = new Map(pairs.map(([left, right], rank) => [`${left} ${right}`, rank]).reverse());
    const { suffix, words } = KINDS[kind];
    const kept = new Set();
    for (const word of new Set(pieces.flatMap((piece) => words(piece, false)))) {
        const symbols = Array.from(utf8(word), (byte) => BYTE_CHARACTERS[byte]);
        symbols[symbols.length - 1] += suffix;
        for (;;) {
            let best = Infinity;
            let at = -1;
            for (let index = 0; index + 1 < symbols.length; index++) {
                const rank = ranks.get(`${symbols[index]} ${symbols[index + 1]}`);
                if (rank !== undefined) {
                    kept.add(rank);
                    if (rank < best) {
                        best = rank;
                        at = index;
                    }
                }
            }
            if (at < 0) {
                break;
            }
            symbols.splice(at, 2, symbols[at] + symbols[at + 1]);
        }
    }
    const used = [...kept].sort((a, b) => a - b).map((rank) => pairs[rank]);
    const tokens = [...BYTE_CHARACTERS, ...BYTE_CHARACTERS.map((character) => character + suffix), ...used.map(([left, right]) => left + right), ...SPECIAL];
    return { "vocabulary": excerpt(vocabulary, tokens), "merges": used.map((pair) => pair.join(" ")) };
}

// BERT's excerpt: { vocabulary }, every part of every word, as a word's start and as its rest.
function wordPieceExcerpt({ vocabulary }) {
    const full = Object.fromEntries(vocabulary.split("\n").map((token, id) => [token, id]));
    const tokens = [...SPECIAL];
    for (const lowercase of [true, false]) {
        const settings = { "cleanText": true, "splitChinese": true, "stripAccents": lowercase, lowercase };
        for (const word of new Set(pieces.flatMap((piece) => basicWords(piece, settings)))) {
            const characters = Array.from(word);
            for (let start = 0; start < characters.length; start++) {
                for (let end = start + 1; end <= characters.length; end++) {
                    tokens.push((start > 0 ? "##" : "") + characters.slice(start, end).join(""));
                }
            }
        }
    }
    return { "vocabulary": excerpt(full, tokens) };
}

const { python, problem } = findPython(["tokenizers"], "pytorch");
const missing = problem ?? await tokenizerFilesMissing();
if (missing) {
    console.error(`The fixtures cannot be written: ${missing}.`);
    process.exit(1);
}
const { version, ...expected } = referenceIds(python, TEXTS);
const files = {
    "gpt2": bytePairExcerpt(await load("gpt2-tokenizer", { "download": false }), "gpt2"),
    "clip": bytePairExcerpt(await load("clip-tokenizer", { "download": false }), "clip"),
    "bert": wordPieceExcerpt(await load("bert-tokenizer", { "download": false }))
};
assert.deepEqual(idsOf(tokenizersOf(files), TEXTS), expected, "the excerpts give other ids than the whole vocabularies");

const lines = [
    "// The ids that the tokenizers of GPT-2, CLIP and BERT (base, uncased) give for the texts of",
    "// tests/helpers/tokenizer-texts.js, text by text, and of each vocabulary the excerpt that those",
    "// texts need (real tokens with their real ids; of the merges those the texts' words meet, in",
    "// the file's order): the real tokenizers' behaviour, pinned without their files.",
    "//",
    `// Written by tests/helpers/tokenizer-fixtures.mjs, which says how the excerpts are made: the ids are those of Python's tokenizers ${version}`,
    "// (Hugging Face's) on the files that datasets/sources.mjs names (openai-community/gpt2, openai/clip-vit-base-patch32,",
    "// google-bert/bert-base-uncased, at the revisions there): \"parsed\" as each tokenizer.json makes the tokenizer (special tokens",
    "// found in the text, the start and end tokens added), \"plain\" from the vocabulary files with neither, BERT's \"cased\" plain",
    "// without lowercasing, and \"decoded\" its parsed ids as text without the special tokens. The vocabularies are OpenAI's (GPT-2",
    "// and CLIP, MIT License) and Google's (BERT, Apache License 2.0). Do not edit: write it again.",
    "",
    `export const TEXT_COUNT = ${TEXTS.length};`,
    ""
];
for (const [name, file] of Object.entries(files)) {
    lines.push(`export const ${name.toUpperCase()} = {`);
    const entries = Object.entries({ ...file, ...expected[name] });
    entries.forEach(([key, value], index) => lines.push(`    "${key}": ${JSON.stringify(value)}${index + 1 < entries.length ? "," : ""}`));
    lines.push("};", "");
}
const target = new URL("../unit/model/tokenizer-fixtures.js", import.meta.url);
writeFileSync(target, lines.join("\n").trimEnd() + "\n");
console.log(`Wrote ${TEXTS.length} texts' ids of tokenizers ${version}: ${Object.entries(files).map(([name, file]) => `${name} ${Object.keys(file.vocabulary).length} tokens`).join(", ")}.`);
