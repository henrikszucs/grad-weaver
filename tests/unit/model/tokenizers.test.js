// gw.data.tokenizers.BytePair on vocabularies made up here: the merging (the file's order, the
// leftmost pair first, a long word as a short one), GPT-2's and CLIP's ways with a text, special
// tokens, padding, decoding and the streaming decoder, a tokenizer.json, and what is refused. The
// real vocabularies' ids are in tokenizer-fixtures.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Random } from "../../../src/core/random.js";
import { BYTE_CHARACTERS } from "../../../src/data/tokenizers/bytes.js";
import { Merges, readMerges } from "../../../src/data/tokenizers/merges.js";
import gw from "../../../src/index.js";

const { BytePair } = gw.data.tokenizers;

// A vocabulary of the bytes (with `suffix`, also of the bytes that end a word), what the merges
// make, and the special tokens, numbered in that order.
function vocabularyOf(merges, special = [], suffix = "") {
    const tokens = [...BYTE_CHARACTERS, ...(suffix === "" ? [] : BYTE_CHARACTERS.map((character) => character + suffix)), ...merges.map((merge) => merge.replace(" ", "")), ...special];
    return Object.fromEntries(tokens.map((token, id) => [token, id]));
}

const GPT2_MERGES = ["h e", "l l", "he ll", "hell o", "Ġ w", "a a", "aa a", "Ġ hello"];
const gpt2 = (options = {}) => new BytePair({ "vocabulary": vocabularyOf(GPT2_MERGES, ["<|endoftext|>"]), "merges": `#version: 0.2\n${GPT2_MERGES.join("\n")}\n`, ...options });
const CLIP_MERGES = ["c a", "ca t</w>", "a</w> b"];
const clip = () => new BytePair({ "vocabulary": vocabularyOf(CLIP_MERGES, ["<|startoftext|>", "<|endoftext|>"], "</w>"), "merges": CLIP_MERGES, "kind": "clip" });

const bytes = (text) => Array.from(new TextEncoder().encode(text));

test("BytePair merges the pairs in the file's order, the leftmost first, each word on its own", () => {
    const tokenizer = gpt2();
    const id = (token) => tokenizer.id(token);
    assert.equal(tokenizer.size, 256 + GPT2_MERGES.length + 1);
    assert.deepEqual([...tokenizer.encode("hello")], [id("hello")]);
    assert.deepEqual([...tokenizer.encode("hello world")], [id("hello"), id("Ġw"), ...bytes("orld")]);
    // "a a" comes before "aa a": every pair of a's is joined first, from the left, then what is left over.
    assert.deepEqual([...tokenizer.encode("aaaa")], [id("aa"), id("aa")]);
    assert.deepEqual([...tokenizer.encode("aaa")], [id("aaa")]);
    assert.deepEqual([...tokenizer.encode("aaaaa")], [id("aa"), id("aaa")]);
    // The space before a word is part of it.
    assert.deepEqual([...tokenizer.encode(" hello")], [id("Ġhello")]);
    assert.ok(tokenizer.encode("") instanceof Int32Array);
    assert.equal(tokenizer.encode("").length, 0);
});

test("BytePair cuts a text as GPT-2 does: contractions, a space with its word, whitespace, bytes of any character", () => {
    const tokenizer = gpt2();
    const text = "it's  a\n\n naïve 😀 日本 x y\u0085z";
    const ids = tokenizer.encode(text);
    assert.equal(tokenizer.decode(ids), text);
    // Without merges for them, every byte is a token of its own.
    assert.deepEqual([...tokenizer.encode("é😀")], bytes("é😀"));
    // The last space of a run goes with the word behind it: "Ġw" is found after two spaces.
    assert.deepEqual([...tokenizer.encode("a  w")], [97, 32, tokenizer.id("Ġw")]);
    assert.deepEqual([...tokenizer.encode("a  w")], [97, ...bytes("  "), 119]);
});

test("a long word is merged as a short one, without taking the square of its length", () => {
    const pairs = readMerges(["a a", "a b", "aa b", "b a", "aab aa", "ab ab", "ba b", "b b", "aa aa"]);
    const merges = new Merges(pairs, "");
    // The plain way: the best pair of neighbours, the leftmost, one at a time.
    const plain = (word) => {
        const symbols = Array.from(word, (number) => merges.symbols[number]);
        const ranks = new Map(pairs.map(([left, right], rank) => [`${left} ${right}`, rank]));
        for (;;) {
            const found = symbols.slice(0, -1).map((symbol, index) => ranks.get(`${symbol} ${symbols[index + 1]}`) ?? Infinity);
            const best = Math.min(...found);
            if (!(best < Infinity)) {
                return symbols;
            }
            const at = found.indexOf(best);
            symbols.splice(at, 2, symbols[at] + symbols[at + 1]);
        }
    };
    const random = new Random(3, "words");
    for (let round = 0; round < 300; round++) {
        const word = Int32Array.from({ "length": 1 + random.below(120) }, () => 97 + random.below(2));
        const expected = plain(word);
        assert.deepEqual(Array.from(merges.merge(word), (number) => merges.symbols[number]), expected, `round ${round}`);
    }
    const tokenizer = gpt2();
    const long = "a".repeat(1 << 20);
    const ids = tokenizer.encode(`${long} hello`);
    assert.equal(ids.length, (1 << 19) + 1);
    assert.equal(tokenizer.decode(ids), `${long} hello`);
});

test("BytePair finds special tokens in a text only where asked, and passes them over in decoding where asked", () => {
    const tokenizer = gpt2();
    const end = tokenizer.id("<|endoftext|>");
    const text = "hello<|endoftext|>hello";
    assert.deepEqual([...tokenizer.encode(text, { "parseSpecial": true })], [tokenizer.id("hello"), end, tokenizer.id("hello")]);
    assert.deepEqual([...tokenizer.encode(text)], [tokenizer.id("hello"), ...bytes("<|endoftext|>"), tokenizer.id("hello")]);
    assert.equal(tokenizer.decode([tokenizer.id("hello"), end]), "hello<|endoftext|>");
    assert.equal(tokenizer.decode([tokenizer.id("hello"), end], { "skipSpecial": true }), "hello");
    // Tokens of the vocabulary named as special, the longer taken where one starts another.
    const named = new BytePair({ "vocabulary": { ...vocabularyOf(GPT2_MERGES), "<a>": 300, "<a><b>": 301 }, "merges": GPT2_MERGES, "special": ["<a>", "<a><b>"] });
    assert.deepEqual([...named.encode("<a><b><a>x", { "parseSpecial": true })], [301, 300, 120]);
    assert.equal(named.size, 302);
    assert.throws(() => named.decode([299]), RangeError);
});

test("BytePair of CLIP's kind lowercases, collapses whitespace, ends words, and adds the start and end tokens", () => {
    const tokenizer = clip();
    const [start, end] = [tokenizer.id("<|startoftext|>"), tokenizer.id("<|endoftext|>")];
    const cat = tokenizer.id("cat</w>");
    assert.deepEqual([...tokenizer.encode("A  CAT\n")], [start, 97 + 256, cat, end]);
    assert.deepEqual([...tokenizer.encode("a cat", { "addSpecial": false })], [97 + 256, cat]);
    // A merge does not reach over a word's end: "a</w> b" never applies.
    assert.deepEqual([...tokenizer.encode("a b", { "addSpecial": false })], [97 + 256, 98 + 256]);
    // One digit is a word, and so is a contraction's ending.
    assert.deepEqual([...tokenizer.encode("42's", { "addSpecial": false })], [52 + 256, 50 + 256, 39, 115 + 256]);
    assert.equal(tokenizer.decode(tokenizer.encode("A  CAT, a cat")), "<|startoftext|>a cat , a cat <|endoftext|>");
    assert.equal(tokenizer.decode(tokenizer.encode("A  CAT, a cat"), { "skipSpecial": true }), "a cat , a cat");
    // To a length: filled with the end token, or cut with the end token last.
    assert.deepEqual([...tokenizer.encode("cat", { "length": 6 })], [start, cat, end, end, end, end]);
    assert.deepEqual([...tokenizer.encode("cat cat cat cat", { "length": 4 })], [start, cat, cat, end]);
    assert.deepEqual([...tokenizer.encode("cat cat", { "length": 2, "addSpecial": false })], [cat, cat]);
    // GPT-2's kind has no token to fill with unless one is named.
    assert.throws(() => gpt2().encode("hello", { "length": 4 }), /no "pad" token/);
    assert.deepEqual([...gpt2({ "pad": "<|endoftext|>" }).encode("hello", { "length": 3 })], [gpt2().id("hello"), 264, 264]);
});

test("a decoder gives the text token by token and holds back a character's bytes until it is whole", () => {
    const tokenizer = gpt2();
    const stream = tokenizer.decoder();
    const text = "hello é😀";
    const pieces = Array.from(tokenizer.encode(text), (id) => stream.push(id));
    assert.deepEqual(pieces, ["hello", " ", "", "é", "", "", "", "😀"]);
    assert.equal(stream.flush(), "");
    // What generate() hands onToken: a token, or with several prompts one per prompt, null for an ended one.
    assert.equal(stream.push(null), "");
    assert.equal(stream.push([104, null, 105]), "hi");
    // A character that never becomes whole is U+FFFD at the end, as an invalid byte is at once.
    assert.equal(stream.push(0xF0) + stream.push(0x9F), "");
    assert.equal(stream.flush(), "�");
    assert.equal(tokenizer.decode([0xFF, 104]), "�h");
    assert.equal(tokenizer.decode(bytes("﻿a")), "﻿a");
    const skipping = tokenizer.decoder({ "skipSpecial": true });
    assert.equal(skipping.push(tokenizer.id("<|endoftext|>")) + skipping.push(104), "h");
});

// The parts of a tokenizer.json as GPT-2's and CLIP's are written.
const GPT2_JSON = (model = {}, rest = {}) => ({
    "added_tokens": [{ "id": 264, "special": true, "content": "<|endoftext|>" }],
    "normalizer": null,
    "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true },
    "post_processor": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false },
    "decoder": { "type": "ByteLevel" },
    "model": { "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "vocab": vocabularyOf(GPT2_MERGES), "merges": GPT2_MERGES, ...model },
    ...rest
});
const CLIP_PATTERN = "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+";
const CLIP_JSON = () => ({
    "added_tokens": [{ "id": 515, "special": true, "content": "<|startoftext|>" }, { "id": 516, "special": true, "content": "<|endoftext|>" }],
    "normalizer": { "type": "Sequence", "normalizers": [{ "type": "NFC" }, { "type": "Replace", "pattern": { "Regex": "\\s+" }, "content": " " }, { "type": "Lowercase" }] },
    "pre_tokenizer": { "type": "Sequence", "pretokenizers": [{ "type": "Split", "pattern": { "Regex": CLIP_PATTERN }, "behavior": "Removed", "invert": true }, { "type": "ByteLevel", "add_prefix_space": false }] },
    "post_processor": { "type": "RobertaProcessing", "sep": ["<|endoftext|>", 516], "cls": ["<|startoftext|>", 515] },
    "model": { "type": "BPE", "unk_token": "<|endoftext|>", "end_of_word_suffix": "</w>", "vocab": vocabularyOf(CLIP_MERGES, ["<|startoftext|>", "<|endoftext|>"], "</w>"), "merges": CLIP_MERGES.map((merge) => merge.split(" ")) }
});

test("BytePair takes a tokenizer.json of GPT-2's kind or CLIP's, and refuses any other by what it holds", () => {
    const texts = ["hello  world", "A cat's hello<|endoftext|>aaa"];
    for (const text of texts) {
        assert.deepEqual(new BytePair({ "tokenizer": GPT2_JSON() }).encode(text, { "parseSpecial": true }), gpt2().encode(text, { "parseSpecial": true }));
        assert.deepEqual(new BytePair({ "tokenizer": CLIP_JSON() }).encode(text, { "parseSpecial": true }), clip().encode(text, { "parseSpecial": true }));
    }
    // RoBERTa's kind: a space put first, the start and end tokens of its post-processor.
    const roberta = new BytePair({ "tokenizer": GPT2_JSON({}, {
        "added_tokens": [{ "id": 264, "special": true, "content": "<s>" }, { "id": 265, "special": true, "content": "</s>" }],
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": true },
        "post_processor": { "type": "RobertaProcessing", "sep": ["</s>", 265], "cls": ["<s>", 264] }
    }) });
    assert.deepEqual([...roberta.encode("hello")], [264, roberta.id("Ġhello"), 265]);
    assert.throws(() => new BytePair({ "tokenizer": GPT2_JSON({ "type": "Unigram" }) }), /not byte-pair encoding as GPT-2's or CLIP's: it holds a model of type Unigram/);
    assert.throws(() => new BytePair({ "tokenizer": GPT2_JSON({}, { "pre_tokenizer": { "type": "Metaspace" } }) }), /the pre-tokenizer Metaspace/);
    assert.throws(() => new BytePair({ "tokenizer": GPT2_JSON({}, { "normalizer": { "type": "NFKC" } }) }), /the normalizer NFKC/);
    assert.throws(() => new BytePair({ "tokenizer": GPT2_JSON({ "dropout": 0.1 }) }), /dropout/);
    assert.throws(() => new BytePair({ "tokenizer": { "model": {} } }), /a parsed tokenizer.json/);
    assert.throws(() => new BytePair({ "tokenizer": GPT2_JSON(), "kind": "gpt2" }), /says everything itself/);
});

test("BytePair refuses options it does not have, and what it cannot use", () => {
    const vocabulary = vocabularyOf(GPT2_MERGES);
    assert.throws(() => new BytePair({ vocabulary, "merges": GPT2_MERGES, "vocab": {} }), /there is no option "vocab"/);
    assert.throws(() => new BytePair({ vocabulary }), /needs "vocabulary" and "merges"/);
    assert.throws(() => new BytePair({ vocabulary, "merges": GPT2_MERGES, "kind": "bert" }), /kind must be "gpt2" or "clip"/);
    assert.throws(() => new BytePair({ vocabulary, "merges": GPT2_MERGES, "kind": "clip" }), /the start token, "<\|startoftext\|>", is not in the vocabulary/);
    assert.throws(() => new BytePair({ vocabulary, "merges": GPT2_MERGES, "special": ["<nope>"] }), /the special token "<nope>" is not in the vocabulary/);
    assert.throws(() => new BytePair({ vocabulary, "merges": ["a b c"] }), /two symbols/);
    assert.throws(() => new BytePair({ "vocabulary": { "a": -1 }, "merges": [] }), /an integer of 0 or more/);
    const tokenizer = gpt2();
    assert.throws(() => tokenizer.encode("a", { "special": true }), /there is no option "special"/);
    assert.throws(() => tokenizer.encode(5), /takes a string/);
    assert.throws(() => tokenizer.encode("a", { "length": 0 }), /length must be an integer of 1 or more/);
    assert.throws(() => tokenizer.decode([1], { "skip": true }), /there is no option "skip"/);
    assert.throws(() => tokenizer.decode([1e6]), /there is no token 1000000/);
    // A vocabulary that lacks a token the text needs says which.
    const lacking = new BytePair({ "vocabulary": { "a": 0 }, "merges": [] });
    assert.deepEqual([...lacking.encode("aa")], [0, 0]);
    assert.throws(() => lacking.encode("ab"), /has no token "b"/);
});
