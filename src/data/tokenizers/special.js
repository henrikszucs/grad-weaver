// What the tokenizers share: the vocabulary's tables, special tokens found in a text, the options
// of encode() and decode(), and ids brought to a length.

import { requireOptions } from "../../core/options.js";

/**
 * A vocabulary's tokens by id, from tokens with their ids (an object, as a `vocab.json` holds).
 * `what` names the tokenizer in a message.
 */
export function tokensById(vocabulary, what) {
    if (vocabulary === null || typeof vocabulary !== "object" || Array.isArray(vocabulary)) {
        throw new TypeError(`${what}: the vocabulary must be an object of tokens and their ids.`);
    }
    const tokens = [];
    for (const [token, id] of Object.entries(vocabulary)) {
        if (!Number.isInteger(id) || id < 0 || id > 0x7FFFFFFF) {
            throw new TypeError(`${what}: the id of the token ${JSON.stringify(token)} must be an integer of 0 or more, not ${id}.`);
        }
        tokens[id] = token;
    }
    return tokens;
}

/** The id of a token that the vocabulary must have, as `role` ("the padding token"). */
export function requiredId(ids, token, role, what) {
    const id = ids.get(token);
    if (id === undefined) {
        throw new TypeError(`${what}: ${role}, ${JSON.stringify(token)}, is not in the vocabulary.`);
    }
    return id;
}

const escaped = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// A pattern for a text in either case of each letter (a token found in a lowercased text).
const inEitherCase = (text) => Array.from(text, (letter) => {
    const [lower, upper] = [letter.toLowerCase(), letter.toUpperCase()];
    return lower !== upper && lower.length === letter.length && upper.length === letter.length ? `[${lower}${upper}]` : escaped(letter);
}).join("");
const WORD_CHARACTER = "[\\p{L}\\p{N}_]";

/**
 * A function that cuts a text at the special tokens (`added`: [{ content, id }], each with the
 * flags a tokenizer.json gives an added token, false where left out): it returns the pieces in
 * order, a string for text between and a number for a token found. Where one token starts
 * another, the longer is taken.
 * - lstrip, rstrip: the whitespace before, or after, the token belongs to it (RoBERTa's "<mask>").
 * - singleWord:     found only where no letter, digit or "_" stands next to it.
 * - folds:          found in either case of its letters: a token that is matched in the text as
 *                   the normalizer lowercases it (CLIP's "<|startoftext|>").
 */
export function specialSplitter(added) {
    const tokens = [...added].sort((a, b) => b.content.length - a.content.length);
    if (tokens.length === 0) {
        return (text) => [text];
    }
    const pattern = new RegExp(tokens.map(({ content, lstrip, rstrip, singleWord, folds }) => {
        const found = `(${folds ? inEitherCase(content) : escaped(content)})`;
        return `${lstrip ? "\\s*" : ""}${singleWord ? `(?<!${WORD_CHARACTER})${found}(?!${WORD_CHARACTER})` : found}${rstrip ? "\\s*" : ""}`;
    }).join("|"), "gu");
    return (text) => {
        const pieces = [];
        let from = 0;
        for (const match of text.matchAll(pattern)) {
            pieces.push(text.slice(from, match.index), tokens[match.findIndex((group, index) => index > 0 && group !== undefined) - 1].id);
            from = match.index + match[0].length;
        }
        pieces.push(text.slice(from));
        return pieces;
    };
}

/** The options of encode(), checked, with their defaults. */
export function encodeOptions(options, what) {
    const { parseSpecial = false, addSpecial = true, length = null } = requireOptions(options, ["parseSpecial", "addSpecial", "length"], `The options of ${what}.encode()`);
    if (length !== null && (!Number.isInteger(length) || length < 1)) {
        throw new TypeError(`${what}.encode(): length must be an integer of 1 or more, not ${length}.`);
    }
    return { "parseSpecial": Boolean(parseSpecial), "addSpecial": Boolean(addSpecial), length };
}

/** Whether decode() or decoder() is to pass over the special tokens. */
export function skipsSpecial(options, what) {
    return Boolean(requireOptions(options, ["skipSpecial"], `The options of ${what}`).skipSpecial);
}

/**
 * The ids of a text as an Int32Array: with `start` and `end` around them where given (null:
 * none), and brought to `length` where given: cut, its last id then `end`, or filled with `pad`.
 */
export function finish(ids, { start, end, length, pad }, what) {
    const all = [...(start === null ? [] : [start]), ...ids, ...(end === null ? [] : [end])];
    if (length === null) {
        return Int32Array.from(all);
    }
    if (all.length < length && pad === null) {
        throw new TypeError(`${what}.encode(): the text has ${all.length} tokens and nothing to fill ${length} with: the tokenizer has no "pad" token.`);
    }
    const result = new Int32Array(length).fill(pad ?? 0);
    result.set(all.length > length ? all.slice(0, length) : all);
    if (all.length > length && end !== null) {
        result[length - 1] = end;
    }
    return result;
}

/** An id that is one of `tokens` (the tokens by id), or a RangeError. */
export function checkedId(id, tokens, what) {
    if (!Number.isInteger(id) || id < 0 || id >= tokens.length || tokens[id] === undefined) {
        throw new RangeError(`${what}: there is no token ${id}.`);
    }
    return id;
}
