// BERT's basic tokenization, which comes before WordPiece: the text cleaned (control characters
// dropped, every whitespace a space), Chinese characters set apart, accents stripped and letters
// lowercased where asked, then cut at whitespace and around each punctuation character. In the
// order and with the character classes of Hugging Face's tokenizers (BertNormalizer,
// BertPreTokenizer).

import { lowercase, SPACE } from "./words.js";

// U+0000, U+FFFD and the control characters (controls, formats such as the zero-width joiner,
// private ones; not the unassigned, which BERT's own code drops too), but tab, line feed and
// carriage return.
const DROPPED = /[\0�]|(?![\t\n\r])[\p{Cc}\p{Cf}\p{Co}]/gu;
const WHITESPACE = /[\t\n\r\p{Z}]/gu;
// The CJK ideographs: each is a word of its own.
const CHINESE = /[\u4E00-\u9FFF\u3400-\u4DBF\u{20000}-\u{2A6DF}\u{2A700}-\u{2B73F}\u{2B740}-\u{2B81F}\u{2B920}-\u{2CEAF}\uF900-\uFAFF\u{2F800}-\u{2FA1F}]/gu;
const ACCENTS = /\p{Mn}/gu;
// Punctuation: ASCII's (which has signs that Unicode calls symbols: $, +, <, ^, `, |, ~) and
// Unicode's.
const PUNCTUATION = "!-\\/:-@\\[-`{-~\\p{P}";
const WORDS = new RegExp(`[${PUNCTUATION}]|[^${PUNCTUATION}${SPACE}]+`, "gu");

/** The words of a text: `{ cleanText, splitChinese, stripAccents, lowercase }` say what is done to it. */
export function basicWords(text, options) {
    let cleaned = text;
    if (options.cleanText) {
        cleaned = cleaned.replace(DROPPED, "").replace(WHITESPACE, " ");
    }
    if (options.splitChinese) {
        cleaned = cleaned.replace(CHINESE, " $& ");
    }
    if (options.stripAccents) {
        cleaned = cleaned.normalize("NFD").replace(ACCENTS, "");
    }
    if (options.lowercase) {
        cleaned = lowercase(cleaned);
    }
    return cleaned.match(WORDS) ?? [];
}

/**
 * A decoded token cleaned up as BERT's decoder does: no space before a punctuation mark or a
 * contraction's ending.
 */
export function cleanedUp(text) {
    return text.replaceAll(" .", ".").replaceAll(" ?", "?").replaceAll(" !", "!").replaceAll(" ,", ",").replaceAll(" ' ", "'")
        .replaceAll(" n't", "n't").replaceAll(" 'm", "'m").replaceAll(" do not", " don't").replaceAll(" 's", "'s")
        .replaceAll(" 've", "'ve").replaceAll(" 're", "'re");
}
