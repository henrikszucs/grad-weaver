// gw.data.tokenizers.BytePair: byte-pair encoding over bytes, as GPT-2 does it (vocab.json and
// merges.txt: a text is cut into words, each word is its UTF-8 bytes, and the pairs of the merges
// file are joined in its order) and as CLIP does it (the text in lowercase, its whitespace
// collapsed, "</w>" at each word's end, a start and an end token around it), from those files or
// from a tokenizer.json that describes one of the two.

import { requireOptions } from "../../core/options.js";
import { bytesOfToken, utf8 } from "./bytes.js";
import { bytePairOf } from "./json.js";
import { Merges, readMerges } from "./merges.js";
import { checkedId, encodeOptions, finish, requiredId, skipsSpecial, specialSplitter, tokensById } from "./special.js";
import { ByteStream } from "./stream.js";
import { KINDS } from "./words.js";

const NAME = "gw.data.tokenizers.BytePair";
const OPTIONS = ["vocabulary", "merges", "tokenizer", "kind", "special", "pad"];
// The special tokens of each kind's own files, where the vocabulary has them.
const SPECIAL = { "gpt2": ["<|endoftext|>"], "clip": ["<|startoftext|>", "<|endoftext|>"] };
// Words up to this length are remembered with their tokens, this many at most.
const CACHED_LENGTH = 64;
const CACHED_WORDS = 65536;
const NOTHING = new Uint8Array(0);

// What the options describe, in the shape that a tokenizer.json is read into (json.js).
function described(options) {
    const { vocabulary, merges, tokenizer, kind, special, pad } = requireOptions(options, OPTIONS, `The options of ${NAME}`);
    if (tokenizer !== undefined) {
        if (vocabulary !== undefined || merges !== undefined || kind !== undefined || special !== undefined) {
            throw new TypeError(`${NAME}: a "tokenizer" (a tokenizer.json) says everything itself: give it without "vocabulary", "merges", "kind" and "special".`);
        }
        return { ...bytePairOf(tokenizer), pad };
    }
    if (kind !== undefined && !Object.hasOwn(KINDS, kind)) {
        throw new TypeError(`${NAME}: kind must be "gpt2" or "clip", not ${JSON.stringify(kind)}.`);
    }
    if (vocabulary === undefined || merges === undefined) {
        throw new TypeError(`${NAME} needs "vocabulary" and "merges" (a vocab.json, parsed, and the text of a merges.txt), or "tokenizer" (a tokenizer.json, parsed).`);
    }
    if (special !== undefined && !(Array.isArray(special) && special.every((token) => typeof token === "string" && token !== ""))) {
        throw new TypeError(`${NAME}: special must be an array of tokens.`);
    }
    const clip = kind === "clip";
    const named = special ?? SPECIAL[kind ?? "gpt2"].filter((token) => Object.hasOwn(vocabulary, token));
    const added = named.map((content) => ({ content, "id": vocabulary[content], "special": true }));
    return {
        "kind": kind ?? "gpt2", vocabulary, merges, added, pad, "unknown": null, "prefixSpace": false,
        "start": clip ? "<|startoftext|>" : null,
        "end": clip ? "<|endoftext|>" : null
    };
}

export class BytePair {
    #kind;
    #merges;
    // The tokens by id, the ids by token, and each symbol's id (-1 where the vocabulary lacks it).
    #tokens;
    #ids;
    #symbolIds;
    // The special tokens: all of them by text (found in a text where asked), and those that
    // decode() passes over where asked.
    #special = new Map();
    #split;
    #skipped = new Set();
    #start;
    #end;
    #pad;
    #unknown;
    #prefixSpace;
    #cache = new Map();
    #bytes = [];

    constructor(options) {
        const { kind, vocabulary, merges, added, pad, unknown, prefixSpace, start, end } = described(options);
        this.#kind = KINDS[kind];
        this.#tokens = tokensById(vocabulary, NAME);
        for (const { content, id, special } of added) {
            if (!Number.isInteger(id) || id < 0) {
                throw new TypeError(`${NAME}: the special token ${JSON.stringify(content)} is not in the vocabulary.`);
            }
            this.#tokens[id] = content;
            this.#special.set(content, id);
            if (special) {
                this.#skipped.add(id);
            }
        }
        this.#ids = new Map();
        this.#tokens.forEach((token, id) => this.#ids.set(token, id));
        this.#merges = new Merges(readMerges(merges), this.#kind.suffix);
        this.#symbolIds = Int32Array.from(this.#merges.symbols, (symbol) => this.#ids.get(symbol) ?? -1);
        this.#split = specialSplitter(this.#special);
        this.#start = start === null ? null : requiredId(this.#ids, start, "the start token", NAME);
        this.#end = end === null ? null : requiredId(this.#ids, end, "the end token", NAME);
        const filler = pad ?? (kind === "clip" ? end : null);
        this.#pad = filler === null ? null : requiredId(this.#ids, filler, "the padding token", NAME);
        this.#unknown = unknown === null ? null : this.#ids.get(unknown) ?? null;
        this.#prefixSpace = prefixSpace;
    }

    /** The number of ids: one more than the largest. */
    get size() {
        return this.#tokens.length;
    }

    /** The id of a token as the vocabulary writes it ("<|endoftext|>", "Ġthe"), or undefined. */
    id(token) {
        return this.#ids.get(token);
    }

    encode(text, options = {}) {
        const { parseSpecial, addSpecial, length } = encodeOptions(options, NAME);
        if (typeof text !== "string") {
            throw new TypeError(`${NAME}.encode() takes a string.`);
        }
        const ids = [];
        for (const piece of parseSpecial ? this.#split(text) : [text]) {
            if (typeof piece === "number") {
                ids.push(piece);
            } else {
                this.#encodeWords(piece, ids);
            }
        }
        return finish(ids, { "start": addSpecial ? this.#start : null, "end": addSpecial ? this.#end : null, length, "pad": this.#pad }, NAME);
    }

    // Appends the ids of a text without special tokens.
    #encodeWords(text, ids) {
        const cache = this.#cache;
        for (const word of this.#kind.words(text, this.#prefixSpace)) {
            let found = cache.get(word);
            if (found === undefined) {
                found = this.#encodeWord(word);
                if (word.length <= CACHED_LENGTH) {
                    if (cache.size >= CACHED_WORDS) {
                        cache.clear();
                    }
                    cache.set(word, found);
                }
            }
            for (let index = 0; index < found.length; index++) {
                ids.push(found[index]);
            }
        }
    }

    // One word's ids: its bytes as symbols (the last one its word-ending form, in CLIP), merged.
    #encodeWord(word) {
        const symbols = Int32Array.from(utf8(word));
        if (this.#kind.suffix !== "") {
            symbols[symbols.length - 1] += 256;
        }
        return this.#merges.merge(symbols).map((symbol) => {
            const id = this.#symbolIds[symbol];
            if (id >= 0) {
                return id;
            }
            if (this.#unknown === null) {
                throw new Error(`${NAME}: the vocabulary has no token ${JSON.stringify(this.#merges.symbols[symbol])}, which the text needs.`);
            }
            return this.#unknown;
        });
    }

    // The bytes a token stands for; a word's end in CLIP is a space.
    #bytesOf(id) {
        let bytes = this.#bytes[checkedId(id, this.#tokens, NAME)];
        if (bytes === undefined) {
            const token = this.#tokens[id];
            const suffix = this.#kind.suffix;
            if (this.#special.has(token)) {
                bytes = utf8(token);
            } else if (suffix !== "" && token.endsWith(suffix)) {
                const word = bytesOfToken(token.slice(0, -suffix.length));
                bytes = word === null ? utf8(token) : Uint8Array.of(...word, 32);
            } else {
                bytes = bytesOfToken(token) ?? utf8(token);
            }
            this.#bytes[id] = bytes;
        }
        return bytes;
    }

    decode(ids, options = {}) {
        const stream = this.decoder(options);
        const text = stream.push(ids) + stream.flush();
        return this.#kind.suffix !== "" && text.endsWith(" ") ? text.slice(0, -1) : text;
    }

    decoder(options = {}) {
        const skip = skipsSpecial(options, `${NAME}'s decode() and decoder()`);
        return new ByteStream((id) => (skip && this.#skipped.has(id) ? NOTHING : this.#bytesOf(id)));
    }
}
