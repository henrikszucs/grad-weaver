// gw.data.tokenizers.WordPiece: BERT's tokenizer (vocab.txt, or a tokenizer.json that describes
// one): basic tokenization (basic.js), then each word as the longest pieces of the vocabulary
// that make it up, from its start, every piece after the first written with "##"; a word that
// cannot be made up is the unknown token.

import { requireOptions } from "../../core/options.js";
import { basicWords, cleanedUp } from "./basic.js";
import { wordPieceOf } from "./json.js";
import { checkedId, encodeOptions, finish, requiredId, skipsSpecial, specialSplitter, tokensById } from "./special.js";
import { TextStream } from "./stream.js";

const NAME = "gw.data.tokenizers.WordPiece";
const OPTIONS = ["vocabulary", "tokenizer", "lowercase", "stripAccents", "splitChinese", "unknown", "start", "end", "pad", "special"];
const CACHED_WORDS = 65536;

// A vocabulary as tokens with their ids: of a vocab.txt's text or lines, a token a line.
function vocabularyOf(vocabulary) {
    if (typeof vocabulary !== "string" && !Array.isArray(vocabulary)) {
        return vocabulary;
    }
    // A copy: the caller's own array keeps its last line.
    const lines = typeof vocabulary === "string" ? vocabulary.split("\n").map((line) => line.replace(/\r$/, "")) : [...vocabulary];
    if (lines.at(-1) === "") {
        lines.pop();
    }
    return Object.fromEntries(lines.map((token, id) => [token, id]));
}

// What the options describe, in the shape that a tokenizer.json is read into (json.js).
function described(options) {
    const { vocabulary, tokenizer, special, ...rest } = requireOptions(options, OPTIONS, `The options of ${NAME}`);
    if (tokenizer !== undefined) {
        if (vocabulary !== undefined || special !== undefined || Object.keys(rest).some((name) => name !== "pad")) {
            throw new TypeError(`${NAME}: a "tokenizer" (a tokenizer.json) says everything itself: give it with no other option but "pad".`);
        }
        const read = wordPieceOf(tokenizer);
        return { ...read, "pad": rest.pad ?? (Object.hasOwn(read.vocabulary, "[PAD]") ? "[PAD]" : null) };
    }
    if (vocabulary === undefined) {
        throw new TypeError(`${NAME} needs "vocabulary" (the text of a vocab.txt), or "tokenizer" (a tokenizer.json, parsed).`);
    }
    if (special !== undefined && !(Array.isArray(special) && special.every((token) => typeof token === "string" && token !== ""))) {
        throw new TypeError(`${NAME}: special must be an array of tokens.`);
    }
    const tokens = vocabularyOf(vocabulary);
    // Where the vocabulary lacks BERT's own start, end or padding token, there is none.
    const named = (given, usual) => given ?? (Object.hasOwn(tokens, usual) ? usual : null);
    const lowercase = rest.lowercase ?? true;
    const described = {
        "vocabulary": tokens, lowercase,
        "stripAccents": rest.stripAccents ?? lowercase,
        "splitChinese": rest.splitChinese ?? true,
        "cleanText": true, "cleanUp": true, "prefix": "##", "maxWordLength": 100,
        "unknown": rest.unknown ?? "[UNK]",
        "start": named(rest.start, "[CLS]"),
        "end": named(rest.end, "[SEP]"),
        "pad": named(rest.pad, "[PAD]")
    };
    const usual = [described.unknown, described.start, described.end, described.pad, "[MASK]"].filter((token) => token !== null && Object.hasOwn(tokens, token));
    return { ...described, "added": [...new Set(special ?? usual)].map((content) => ({ content, "id": tokens[content], "special": true })) };
}

export class WordPiece {
    #settings;
    #tokens;
    #ids = new Map();
    #special = new Map();
    #split;
    #skipped = new Set();
    #unknown;
    #start;
    #end;
    #pad;
    #cache = new Map();

    constructor(options) {
        const settings = described(options);
        this.#settings = settings;
        this.#tokens = tokensById(settings.vocabulary, NAME);
        for (const { content, id, special } of settings.added) {
            if (!Number.isInteger(id) || id < 0) {
                throw new TypeError(`${NAME}: the special token ${JSON.stringify(content)} is not in the vocabulary.`);
            }
            this.#tokens[id] = content;
            this.#special.set(content, id);
            if (special) {
                this.#skipped.add(id);
            }
        }
        this.#tokens.forEach((token, id) => this.#ids.set(token, id));
        this.#split = specialSplitter(settings.added);
        const idOf = (token, role) => (token === null || token === undefined ? null : requiredId(this.#ids, token, role, NAME));
        this.#unknown = idOf(settings.unknown, "the unknown token");
        this.#start = idOf(settings.start, "the start token");
        this.#end = idOf(settings.end, "the end token");
        this.#pad = idOf(settings.pad, "the padding token");
    }

    /** The number of ids: one more than the largest. */
    get size() {
        return this.#tokens.length;
    }

    /** The id of a token as the vocabulary writes it ("[MASK]", "##ing"), or undefined. */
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
                continue;
            }
            for (const word of basicWords(piece, this.#settings)) {
                let found = this.#cache.get(word);
                if (found === undefined) {
                    found = this.#pieces(word);
                    if (this.#cache.size >= CACHED_WORDS) {
                        this.#cache.clear();
                    }
                    this.#cache.set(word, found);
                }
                ids.push(...found);
            }
        }
        return finish(ids, { "start": addSpecial ? this.#start : null, "end": addSpecial ? this.#end : null, length, "pad": this.#pad }, NAME);
    }

    // A word's pieces: from each place the longest piece the vocabulary has; all or nothing.
    #pieces(word) {
        const characters = Array.from(word);
        if (characters.length > this.#settings.maxWordLength) {
            return [this.#unknown];
        }
        const ids = [];
        for (let start = 0; start < characters.length;) {
            let end = characters.length;
            let found;
            for (; end > start && found === undefined; end--) {
                found = this.#ids.get((start > 0 ? this.#settings.prefix : "") + characters.slice(start, end).join(""));
            }
            if (found === undefined) {
                return [this.#unknown];
            }
            ids.push(found);
            start = end + 1;
        }
        return ids;
    }

    decode(ids, options = {}) {
        return this.decoder(options).push(ids);
    }

    decoder(options = {}) {
        const skip = skipsSpecial(options, `${NAME}'s decode() and decoder()`);
        const { prefix, cleanUp } = this.#settings;
        return new TextStream((id, first) => {
            const token = this.#tokens[checkedId(id, this.#tokens, NAME)];
            if (skip && this.#skipped.has(id)) {
                return null;
            }
            const text = first ? token : token.startsWith(prefix) ? token.slice(prefix.length) : ` ${token}`;
            return cleanUp ? cleanedUp(text) : text;
        });
    }
}
