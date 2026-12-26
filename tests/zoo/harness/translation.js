// The batches of the zoo's translator (datasets/: eng-fra): English sentences into French, of 10
// words at most, each a word or a mark of punctuation a token, lower-cased; each language's words
// numbered by their order of first appearance in the pairs used (after PAD 0, BOS 1, EOS 2): the
// source the English tokens and EOS, the target's input BOS and the French tokens, its classes
// the French tokens and EOS, each padded with PAD to its steps (PAD a class that counts no loss).
// What the translator writes from: the first pair's source, and BOS.

import { load } from "../../../datasets/index.mjs";

/** The tokens of no word: padding (also the class that counts no loss), the start and the end. */
export const PAD = 0;
const [BOS, EOS] = [1, 2];

// A sentence's tokens: its words and marks, lower-cased.
const tokensOf = (sentence) => sentence.toLowerCase().match(/[\p{L}\p{N}'-]+|[^\s\p{L}\p{N}]/gu) ?? [];

/**
 * The batches (modelTest()'s data) of the pairs `from` the list's `start`-th short one: predict,
 * `predict` pairs; step, `batch`; run, `run` batches; generate, the first pair's source and a
 * prompt of BOS; and the vocabularies' sizes and the steps: { batches, sourceVocabulary,
 * targetVocabulary, sourceSteps, targetSteps }.
 */
export async function translationBatches({ steps = 12, start, predict, batch, run }) {
    const short = (await load("eng-fra", { "download": false })).pairs
        .map(([english, french]) => [tokensOf(english), tokensOf(french)])
        .filter(([english, french]) => english.length < steps && french.length < steps);
    const pairs = short.slice(start, start + predict + batch * (run + 1));
    const vocabularies = [new Map(), new Map()];
    const idOf = (side, word) => {
        const words = vocabularies[side];
        if (!words.has(word)) {
            words.set(word, 3 + words.size);
        }
        return words.get(word);
    };
    const sources = new Int32Array(pairs.length * steps);
    const targets = new Int32Array(pairs.length * steps);
    const classes = new Int32Array(pairs.length * steps);
    pairs.forEach(([english, french], index) => {
        sources.set([...english.map((word) => idOf(0, word)), EOS], index * steps);
        const ids = french.map((word) => idOf(1, word));
        targets.set([BOS, ...ids], index * steps);
        classes.set([...ids, EOS], index * steps);
    });
    const part = (from, to) => ({
        "x": [{ "values": sources.slice(from * steps, to * steps), "shape": [to - from, steps] }, { "values": targets.slice(from * steps, to * steps), "shape": [to - from, steps] }],
        "y": { "values": classes.slice(from * steps, to * steps), "shape": [to - from, steps] }
    });
    return {
        "batches": {
            "predict": { "x": part(0, predict).x },
            "step": part(predict, predict + batch),
            "run": part(predict + batch, pairs.length),
            "generate": { "x": [{ "values": sources.slice(0, steps), "shape": [1, steps] }, { "values": Int32Array.of(BOS), "shape": [1, 1] }] }
        },
        "sourceVocabulary": 3 + vocabularies[0].size,
        "targetVocabulary": 3 + vocabularies[1].size,
        "sourceSteps": steps,
        "targetSteps": steps
    };
}
