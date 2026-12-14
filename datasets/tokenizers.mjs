// The loaders of the tokenizers' files: the vocabularies that GPT-2, CLIP and BERT are published
// with, as gw.data.tokenizers takes them. Like the datasets' loaders (index.mjs), they read from
// datasets/downloads/, check the hashes and download what is missing ({ download: false }: an
// error instead).

import { fileBytes } from "./files.mjs";
import { textOf } from "./readers.mjs";

const text = async (name, file, options) => textOf(await fileBytes(name, file, options));

// A byte-pair tokenizer's files: { vocabulary, merges, tokenizer }.
const bytePairFiles = async (name, options) => ({
    "vocabulary": JSON.parse(await text(name, "vocab.json", options)),
    "merges": await text(name, "merges.txt", options),
    "tokenizer": JSON.parse(await text(name, "tokenizer.json", options))
});

/**
 * GPT-2's tokenizer: { vocabulary (vocab.json, parsed), merges (the text of merges.txt),
 * tokenizer (tokenizer.json, parsed) }.
 */
export const loadGpt2Tokenizer = (options) => bytePairFiles("gpt2-tokenizer", options);

/** CLIP's tokenizer: { vocabulary, merges, tokenizer }, as GPT-2's. */
export const loadClipTokenizer = (options) => bytePairFiles("clip-tokenizer", options);

/** BERT's tokenizer (base, uncased): { vocabulary (the text of vocab.txt), tokenizer (tokenizer.json, parsed) }. */
export async function loadBertTokenizer(options) {
    return {
        "vocabulary": await text("bert-tokenizer", "vocab.txt", options),
        "tokenizer": JSON.parse(await text("bert-tokenizer", "tokenizer.json", options))
    };
}
