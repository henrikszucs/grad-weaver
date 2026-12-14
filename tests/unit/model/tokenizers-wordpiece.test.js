// gw.data.tokenizers.WordPiece on a vocabulary made up here: the longest pieces from a word's
// start, the unknown token, BERT's basic tokenization and its options, special tokens, padding,
// decoding, a tokenizer.json, and what is refused. The real vocabulary's ids are in
// tokenizer-fixtures.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";

const { WordPiece } = gw.data.tokenizers;

const TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "un", "##aff", "##able", "##a", "a", "cafe", "café", "Hello", "hello", ",", "!", "'", "t", "don", "中", "文", "x", "##x", ".", "[", "]", "mask"];
const VOCAB_TXT = `${TOKENS.join("\n")}\n`;
const ids = (...tokens) => tokens.map((token) => TOKENS.indexOf(token));
const bert = (options = {}) => new WordPiece({ "vocabulary": VOCAB_TXT, ...options });
const plain = (tokenizer, text) => [...tokenizer.encode(text, { "addSpecial": false })];

test("WordPiece takes the longest pieces from a word's start, and the unknown token for a word it cannot make", () => {
    const tokenizer = bert();
    assert.equal(tokenizer.size, TOKENS.length);
    assert.equal(tokenizer.id("##able"), 7);
    assert.deepEqual(plain(tokenizer, "unaffable"), ids("un", "##aff", "##able"));
    // "##a" would start "##aff": the longer is taken; a word with a part unknown is unknown whole.
    assert.deepEqual(plain(tokenizer, "una"), ids("un", "##a"));
    assert.deepEqual(plain(tokenizer, "unaffably hello"), ids("[UNK]", "hello"));
    // A word of more than 100 characters is unknown, whatever it is made of.
    assert.deepEqual(plain(tokenizer, "x".repeat(100)), [TOKENS.indexOf("x"), ...new Array(99).fill(TOKENS.indexOf("##x"))]);
    assert.deepEqual(plain(tokenizer, "x".repeat(101)), ids("[UNK]"));
    assert.ok(tokenizer.encode("") instanceof Int32Array);
    assert.deepEqual([...tokenizer.encode("hello")], ids("[CLS]", "hello", "[SEP]"));
    assert.deepEqual([...tokenizer.encode("")], ids("[CLS]", "[SEP]"));
});

test("WordPiece cleans, lowercases, strips accents and splits punctuation and Chinese characters as BERT does", () => {
    const tokenizer = bert();
    assert.deepEqual(plain(tokenizer, "Hello,  CAFÉ!\tdon't"), ids("hello", ",", "cafe", "!", "don", "'", "t"));
    assert.deepEqual(plain(tokenizer, "中文a"), ids("中", "文", "a"));
    // Control characters and the zero-width joiner are dropped, every kind of space is a space.
    assert.deepEqual(plain(tokenizer, "hel\u0000lo‍ a　a\u0007"), ids("hello", "a", "a"));
    const cased = bert({ "lowercase": false });
    assert.deepEqual(plain(cased, "Hello hello café café CAFE"), ids("Hello", "hello", "café", "[UNK]", "[UNK]"));
    assert.deepEqual(plain(bert({ "lowercase": false, "stripAccents": true }), "café Hello"), ids("cafe", "Hello"));
    assert.deepEqual(plain(bert({ "stripAccents": false }), "CAFÉ cafe"), ids("café", "cafe"));
    assert.deepEqual(plain(bert({ "splitChinese": false }), "中文 中"), ids("[UNK]", "中"));
});

test("WordPiece finds special tokens in a text only where asked, adds its start and end, and fills to a length", () => {
    const tokenizer = bert();
    assert.deepEqual(plain(tokenizer, "a [MASK] a"), ids("a", "[", "mask", "]", "a"));
    assert.deepEqual([...tokenizer.encode("a [MASK] a", { "parseSpecial": true })], ids("[CLS]", "a", "[MASK]", "a", "[SEP]"));
    assert.deepEqual([...tokenizer.encode("a a", { "length": 6 })], ids("[CLS]", "a", "a", "[SEP]", "[PAD]", "[PAD]"));
    assert.deepEqual([...tokenizer.encode("a a a a a", { "length": 4 })], ids("[CLS]", "a", "a", "[SEP]"));
    // Other names for the tokens; a vocabulary without BERT's has no start, end or padding.
    const named = new WordPiece({ "vocabulary": ["<unk>", "<s>", "</s>", "a"], "unknown": "<unk>", "start": "<s>", "end": "</s>" });
    assert.deepEqual([...named.encode("a b")], [1, 3, 0, 2]);
    assert.throws(() => named.encode("a", { "length": 5 }), /no "pad" token/);
    assert.deepEqual([...new WordPiece({ "vocabulary": { "[UNK]": 7, "a": 3 } }).encode("a b")], [3, 7]);
});

test("WordPiece decodes to text as BERT's decoder does, whole and token by token", () => {
    const tokenizer = bert();
    const encoded = tokenizer.encode("Unaffable, hello! Don't.");
    assert.equal(tokenizer.decode(encoded), "[CLS] unaffable, hello! don ' t. [SEP]");
    assert.equal(tokenizer.decode(encoded, { "skipSpecial": true }), "unaffable, hello! don ' t.");
    const stream = tokenizer.decoder({ "skipSpecial": true });
    assert.deepEqual(Array.from(encoded, (id) => stream.push(id)), ["", "un", "aff", "able", ",", " hello", "!", " don", " '", " t", ".", ""]);
    assert.equal(stream.flush(), "");
    // After flush() a text starts anew: no space before its first token.
    assert.equal(stream.push(ids("hello", "a")), "hello a");
    assert.equal(stream.push(null), "");
    assert.throws(() => tokenizer.decode([TOKENS.length]), RangeError);
});

// A tokenizer.json as BERT's is written.
const BERT_JSON = (normalizer = {}, rest = {}) => ({
    "added_tokens": ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"].map((content, id) => ({ id, "special": true, content })),
    "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true, ...normalizer },
    "pre_tokenizer": { "type": "BertPreTokenizer" },
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [{ "SpecialToken": { "id": "[CLS]", "type_id": 0 } }, { "Sequence": { "id": "A", "type_id": 0 } }, { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }]
    },
    "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
    "model": { "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": Object.fromEntries(TOKENS.map((token, id) => [token, id])) },
    ...rest
});

test("WordPiece takes a tokenizer.json of BERT's kind, and refuses any other by what it holds", () => {
    const text = "Unaffable CAFÉ, [MASK] 中!";
    const made = new WordPiece({ "tokenizer": BERT_JSON() });
    assert.deepEqual(made.encode(text, { "parseSpecial": true }), bert().encode(text, { "parseSpecial": true }));
    assert.equal(made.decode(made.encode(text)), bert().decode(bert().encode(text)));
    assert.deepEqual([...made.encode("a", { "length": 4, "addSpecial": false })].length, 4);
    const cased = new WordPiece({ "tokenizer": BERT_JSON({ "lowercase": false }) });
    assert.deepEqual(plain(cased, "Hello café"), ids("Hello", "café"));
    assert.throws(() => new WordPiece({ "tokenizer": BERT_JSON({ "type": "NFKC" }) }), /not WordPiece as BERT's: it holds a model of type WordPiece, the normalizer NFKC/);
    assert.throws(() => new WordPiece({ "tokenizer": BERT_JSON({}, { "pre_tokenizer": { "type": "Whitespace" } }) }), /the pre-tokenizer Whitespace/);
    assert.throws(() => new WordPiece({ "tokenizer": BERT_JSON(), "lowercase": false }), /says everything itself/);
});

test("WordPiece refuses options it does not have, and what it cannot use", () => {
    assert.throws(() => bert({ "lowerCase": true }), /there is no option "lowerCase"/);
    assert.throws(() => new WordPiece({}), /needs "vocabulary"/);
    assert.throws(() => new WordPiece({ "vocabulary": "a\nb\n" }), /the unknown token, "\[UNK\]", is not in the vocabulary/);
    assert.throws(() => bert({ "start": "<s>" }), /the start token, "<s>", is not in the vocabulary/);
    assert.throws(() => bert({ "special": ["<nope>"] }), /the special token "<nope>" is not in the vocabulary/);
    assert.throws(() => bert().encode("a", { "pad": true }), /there is no option "pad"/);
    assert.throws(() => bert().encode(null), /takes a string/);
});
