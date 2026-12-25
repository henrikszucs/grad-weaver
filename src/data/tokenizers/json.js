// Hugging Face's tokenizer.json, where it describes a tokenizer that is built here: byte-pair
// encoding over bytes (GPT-2's, and those like it: RoBERTa's), CLIP's, and BERT's WordPiece. Any
// other is refused with what the file holds, since a tokenizer that is nearly the right one
// gives wrong ids without a sign.

import { CLIP_PATTERN } from "./words.js";

const typeOf = (part) => (part === null || part === undefined ? "none" : part.type === "Sequence" ? `Sequence(${(part.normalizers ?? part.pretokenizers ?? part.processors ?? []).map(typeOf).join(", ")})` : String(part.type));

// What a file holds, for a message.
function found(json) {
    const model = json.model ?? {};
    const kind = model.type ?? (Array.isArray(model.merges) ? "BPE" : "max_input_chars_per_word" in model ? "WordPiece" : "unknown");
    return `a model of type ${kind}, the normalizer ${typeOf(json.normalizer)}, the pre-tokenizer ${typeOf(json.pre_tokenizer)} and the post-processor ${typeOf(json.post_processor)}`;
}

function refuse(json, wanted, reason) {
    throw new TypeError(`This tokenizer.json is not ${wanted}: it holds ${found(json)}${reason ? ` (${reason})` : ""}.`);
}

function requireFile(json) {
    if (json === null || typeof json !== "object" || json.model === null || typeof json.model !== "object" || json.model.vocab === null || typeof json.model.vocab !== "object") {
        throw new TypeError("The tokenizer must be a parsed tokenizer.json: an object whose model has a vocabulary.");
    }
}

// The tokens a post-processor puts before and after one text: { start, end }, each a token or null.
function boundsOf(json, wanted) {
    const post = json.post_processor;
    if (post === null || post === undefined || post.type === "ByteLevel") {
        return { "start": null, "end": null };
    }
    if (post.type === "RobertaProcessing" || post.type === "BertProcessing") {
        return { "start": post.cls[0], "end": post.sep[0] };
    }
    if (post.type === "TemplateProcessing") {
        if (!Array.isArray(post.single)) {
            return refuse(json, wanted, "its post-processor has no template of one text");
        }
        const at = post.single.findIndex((item) => item.Sequence);
        const before = post.single.slice(0, at).map((item) => item.SpecialToken?.id);
        const after = post.single.slice(at + 1).map((item) => item.SpecialToken?.id);
        if (at >= 0 && before.length <= 1 && after.length <= 1 && [...before, ...after].every((token) => typeof token === "string")) {
            return { "start": before[0] ?? null, "end": after[0] ?? null };
        }
    }
    return refuse(json, wanted, "its post-processor adds more than a token before the text and one after it");
}

/**
 * The added tokens: [{ content, id, special, lstrip, rstrip, singleWord, folds }], the flags as
 * specialSplitter() (special.js) takes them. `lowercases`: whether the file's normalizer does, in
 * which case a token with `normalized` is found in either case.
 */
function addedOf(json, wanted, lowercases) {
    return (json.added_tokens ?? []).map(({ content, id, special, lstrip, rstrip, "single_word": singleWord, normalized }) => {
        if (typeof content !== "string" || content === "") {
            refuse(json, wanted, `its added token ${id} has no text`);
        }
        return { content, id, "special": Boolean(special), "lstrip": Boolean(lstrip), "rstrip": Boolean(rstrip), "singleWord": Boolean(singleWord), "folds": Boolean(normalized) && lowercases };
    });
}

/** What a BytePair is built from, of a tokenizer.json of GPT-2's kind or CLIP's. */
export function bytePairOf(json) {
    requireFile(json);
    const wanted = "byte-pair encoding as GPT-2's or CLIP's";
    const { model, normalizer, "pre_tokenizer": pre } = json;
    if ((model.type ?? "BPE") !== "BPE" || !Array.isArray(model.merges)) {
        refuse(json, wanted);
    }
    if (model.dropout || model.continuing_subword_prefix || model.byte_fallback) {
        refuse(json, wanted, "its model has a dropout, a prefix of continued words or a fallback to bytes");
    }
    // CLIP's normalizer lowercases; GPT-2's kind has none.
    const lowercases = normalizer?.type === "Sequence" && normalizer.normalizers.some((step) => step.type === "Lowercase");
    const shared = { "vocabulary": model.vocab, "merges": model.merges, "added": addedOf(json, wanted, lowercases), "unknown": model.unk_token ?? null, ...boundsOf(json, wanted) };
    const suffix = model.end_of_word_suffix ?? "";
    if (pre?.type === "ByteLevel" && suffix === "" && (normalizer === null || normalizer === undefined)) {
        if (pre.use_regex === false) {
            refuse(json, wanted, "its pre-tokenizer does not split by GPT-2's pattern");
        }
        return { ...shared, "kind": "gpt2", "prefixSpace": Boolean(pre.add_prefix_space) };
    }
    const steps = pre?.type === "Sequence" ? pre.pretokenizers : [];
    const cleaning = normalizer?.type === "Sequence" ? normalizer.normalizers.map((step) => step.type).join(" ") : "";
    if (suffix === "</w>" && steps.length === 2 && steps[0].type === "Split" && steps[0].pattern?.Regex === CLIP_PATTERN && steps[1].type === "ByteLevel" && cleaning === "NFC Replace Lowercase") {
        return { ...shared, "kind": "clip", "prefixSpace": false };
    }
    return refuse(json, wanted);
}

/** What a WordPiece is built from, of a tokenizer.json of BERT's kind. */
export function wordPieceOf(json) {
    requireFile(json);
    const wanted = "WordPiece as BERT's";
    const { model, normalizer, "pre_tokenizer": pre } = json;
    const isWordPiece = model.type === "WordPiece" || (model.type === undefined && !("merges" in model) && "max_input_chars_per_word" in model);
    if (!isWordPiece || normalizer?.type !== "BertNormalizer" || pre?.type !== "BertPreTokenizer") {
        refuse(json, wanted);
    }
    return {
        "vocabulary": model.vocab,
        "added": addedOf(json, wanted, normalizer.lowercase !== false),
        "unknown": model.unk_token ?? "[UNK]",
        "prefix": model.continuing_subword_prefix ?? "##",
        "maxWordLength": model.max_input_chars_per_word ?? 100,
        "lowercase": normalizer.lowercase !== false,
        "stripAccents": normalizer.strip_accents ?? normalizer.lowercase !== false,
        "cleanText": normalizer.clean_text !== false,
        "splitChinese": normalizer.handle_chinese_chars !== false,
        "cleanUp": json.decoder?.cleanup !== false,
        ...boundsOf(json, wanted)
    };
}
