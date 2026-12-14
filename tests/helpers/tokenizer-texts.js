// The texts that the tokenizers are tried on, in the unit tests (against the stored ids of
// tests/unit/model/tokenizer-fixtures.js), on the downloaded vocabularies (tests/datasets/) and
// against Python's tokenizers (tests/reference/): what goes wrong in a tokenizer, a text each.
// Changing them means writing the fixtures again (node tests/helpers/tokenizer-fixtures.mjs).
// Free of Node.

import { Random } from "../../src/core/random.js";

export const TEXTS = [
    "Hello, world!",
    "",
    " ",
    "a",
    " a ",
    "\n",
    "  leading and trailing  ",
    "multiple   spaces\tand\ttabs, a tab\there\vvertical\fform feed",
    "line one\nline two\r\n\r\nline four\n",
    "Trailing space after a newline\n ",
    "I can't, you'll, they've, she'd, we're, I'm, it's, DON'T, it''s 'tis rock'n'roll",
    "Numbers: 0 7 42 1234567890 3.14159 1,000,000 2026-12-14 1e-5 0x1F",
    "pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism",
    "a".repeat(120),
    "naïve café déjà vu, crème brûlée, Ångström, Zürich, São Paulo, ĐỨC",
    "decomposed: cafe\u0301 nai\u0308ve",
    "😀 emoji 👍🏽 and 👨‍👩‍👧‍👦 family, flags 🇭🇺🇯🇵, ❤️",
    "日本語のテキスト、中文文本。한국어 텍스트",
    "Ελληνικά ΟΔΟΣ Русский язык עברית العربية हिन्दी ไทย",
    "MiXeD CaSe, ALLCAPS, camelCaseWord, snake_case_word, kebab-case-word",
    "Punctuation!!! ... ??? --- (parens) [brackets] {braces} <angles> \"quotes\" 'single' `ticks`",
    "symbols: $100 €50 £20 ¥10 50% #tag @user a+b=c x^2 ~/path C:\\dir\\file.txt a|b",
    "https://example.com/path?query=1&other=two#frag user@example.com",
    "<|endoftext|> and <|startoftext|> in a text, [CLS] [SEP] [MASK] [UNK] [PAD] too",
    "non-breaking\u00A0space, ideographic\u3000space, zero\u200Bwidth, soft\u00ADhyphen, bom\uFEFF, nel\u0085, line\u2028separator",
    "control\u0001\u0007\u001B characters, \uFFFD replacement, del\u007F",
    "function add(a, b) {\n    return a + b; // sum\n}\n",
    "The quick brown fox jumps over the lazy dog. THE QUICK BROWN FOX.",
    "ﬁ ligature, ½ fraction, ² superscript, Ⅷ roman, ① circled, １２３ fullwidth ＡＢＣ",
    "İstanbul DİYARBAKIR ǅ ß ẞ straße",
    "𝓗𝓮𝓵𝓵𝓸 𝕨𝕠𝕣𝕝𝕕, 𠀀𠮷 beyond the first plane",
    "ends with spaces   "
];

// What the made-up texts are drawn from: words, signs, spaces of every kind, and letters and
// signs of many scripts.
const PARTS = [
    "the", "The", "THE", "ing", "tion", "un", "'s", "'t", "n't", "'ll", "'", "\"", " ", " ", " ", "  ", "\n", "\t", "\r\n", "\u00A0", "\u3000", "\u2028",
    "\u0085", "\uFEFF", "\u200B", "\u200D", "\u00AD", "\u0301", "\u0308", ".", ",", "!", "?", "-", "_", "(", ")", "<|", "|>", "<|endoftext|>", "[MASK]", "##",
    "0", "1", "42", "½", "²", "é", "É", "ü", "ß", "İ", "Σ", "ς", "σ", "я", "Ж", "中", "文", "日", "の", "한", "ไ", "ह", "ع", "ש", "𠮷", "😀", "👍🏽", "🇯🇵", "$", "€",
    "+", "=", "~", "^", "`", "|", "\\", "/", "@", "#", "%", "&", "*", ";", ":", "a", "b", "e", "s", "t", "x", "Z", "hello", "World", "token", "izer"
];

/** `count` made-up texts of up to `length` parts, the same for the same seed. */
export function madeUpTexts(count, length = 24, seed = 7) {
    const random = new Random(seed, "tokenizer texts");
    return Array.from({ "length": count }, () => Array.from({ "length": 1 + random.below(length) }, () => PARTS[random.below(PARTS.length)]).join(""));
}
