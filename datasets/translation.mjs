// Pairs of sentences for translation.

import { fileBytes } from "./files.mjs";
import { readZip, textOf } from "./readers.mjs";

/**
 * English-French pairs of Tatoeba's sentences, as PyTorch's tutorial of translation ships them
 * (its data.zip: data/eng-fra.txt): { pairs: [[english, french]] }, 135,842 of them, the shortest
 * first, as published.
 */
export async function loadEngFra(options) {
    const files = readZip(await fileBytes("eng-fra", "data.zip", options));
    const text = files.get("data/eng-fra.txt");
    if (!text) {
        throw new Error("PyTorch's data.zip has no data/eng-fra.txt.");
    }
    return { "pairs": textOf(text).split("\n").filter((line) => line.includes("\t")).map((line) => line.trim().split("\t").slice(0, 2)) };
}
