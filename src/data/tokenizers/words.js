// Pre-tokenization for byte-pair encoding: how a text is cut into the words that are merged, each
// on its own, as GPT-2 does it and as CLIP does it. Whitespace is Unicode's White_Space, as in
// Hugging Face's tokenizers (JavaScript's \s lacks U+0085 and has U+FEFF, which is none).

/** Unicode's White_Space, as the inside of a character class. */
export const SPACE = "\\t\\n\\v\\f\\r \\x85\\xA0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000";

// GPT-2's: a contraction's ending, letters, digits or other signs with the one space before them,
// and whitespace (its last character left to the word that follows, where one does).
const GPT2 = new RegExp(`'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^${SPACE}\\p{L}\\p{N}]+|[${SPACE}]+(?![^${SPACE}])|[${SPACE}]+`, "gu");

// CLIP's: its two special tokens, a contraction's ending, letters, one digit, other signs.
// Whitespace belongs to no word.
const CLIP = new RegExp(`<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|\\p{L}+|\\p{N}|[^${SPACE}\\p{L}\\p{N}]+`, "gu");

const SPACES = new RegExp(`[${SPACE}]+`, "gu");

/** CLIP's pattern as a `tokenizer.json` writes it, to tell such a file by. */
export const CLIP_PATTERN = "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+";

/**
 * A text in lowercase, each character on its own as Hugging Face's tokenizers lowercase: a
 * capital sigma at a word's end becomes "σ", not "ς".
 */
export function lowercase(text) {
    return text.includes("\u03A3") ? text.replaceAll("\u03A3", "\u03C3").toLowerCase() : text.toLowerCase();
}

// A special token that CLIP's pattern took as a word is text here (encode() finds special tokens
// only where asked, before the text is cut): cut again as text, as Hugging Face's tokenizers cut it.
const SPECIAL_WORD = /^(<\|)(startoftext|endoftext)(\|>)$/;
const clipWords = (word) => SPECIAL_WORD.exec(word)?.slice(1) ?? word;

/** The kinds: `words` cuts a text into its words (GPT-2's with a space put first where asked), `suffix` ends a word. */
export const KINDS = {
    "gpt2": {
        "suffix": "",
        "words": (text, prefixSpace) => (prefixSpace && text !== "" && !text.startsWith(" ") ? ` ${text}` : text).match(GPT2) ?? []
    },
    "clip": {
        "suffix": "</w>",
        "words": (text) => {
            const words = lowercase(text.normalize("NFC").replace(SPACES, " ")).match(CLIP) ?? [];
            return text.includes("<|") ? words.flatMap(clipWords) : words;
        }
    }
};
