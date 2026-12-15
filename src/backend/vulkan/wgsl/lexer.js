// The lexer of the WGSL that the GPU backends write (index.js): source text into tokens.
// Identifiers, numbers with WGSL's suffixes (u, i, f, h; integers in decimal or hexadecimal,
// kept exactly as bigints where they have no suffix), punctuation of one to three characters,
// and attributes (@name). Comments, line and block, are skipped.

// Punctuation, longest first, so that "<<=" is not read as "<" "<=".
const PUNCTUATION = [
    "<<=", ">>=",
    "->", "&&", "||", "==", "!=", "<=", ">=", "<<", ">>", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "(", ")", "{", "}", "[", "]", "<", ">", ",", ";", ":", ".", "=", "+", "-", "*", "/", "%", "&", "|", "^", "!", "~", "@", "_"
];

const IDENTIFIER = /[A-Za-z_][A-Za-z0-9_]*/y;
// A float: digits with a point or an exponent (or both), or a hexadecimal one is not written by
// the backends; then an optional suffix f or h.
const FLOAT = /(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fh]?|\d+[eE][+-]?\d+[fh]?|\d+[fh]/y;
const INTEGER = /0[xX][0-9a-fA-F]+[iu]?|\d+[iu]?/y;

// An error of the source, with its line.
export class WgslError extends Error {
    constructor(message, line) {
        super(line === undefined ? message : `${message} (line ${line})`);
        this.name = "WgslError";
    }
}

// A number token from its text: { kind: "number", value, type }, where type is the WGSL type of
// a suffixed literal, or "abstract-int" (value a bigint) or "abstract-float".
function numberToken(text, line) {
    const last = text.at(-1);
    const isHex = /^0[xX]/.test(text);
    if (!isHex && (/[.eE]/.test(text) || last === "f" || last === "h")) {
        const suffix = last === "f" || last === "h" ? last : "";
        const value = Number(suffix ? text.slice(0, -1) : text);
        return { "kind": "number", value, "type": suffix === "f" ? "f32" : (suffix === "h" ? "f16" : "abstract-float"), line };
    }
    const suffix = last === "u" || last === "i" ? last : "";
    const digits = suffix ? text.slice(0, -1) : text;
    const value = BigInt(digits);
    if (suffix === "") {
        return { "kind": "number", value, "type": "abstract-int", line };
    }
    const [low, high] = suffix === "u" ? [0n, 2n ** 32n - 1n] : [-(2n ** 31n), 2n ** 31n - 1n];
    if (value < low || value > high) {
        throw new WgslError(`The literal ${text} is out of the range of ${suffix === "u" ? "u32" : "i32"}.`, line);
    }
    return { "kind": "number", "value": Number(value), "type": suffix === "u" ? "u32" : "i32", line };
}

/** The tokens of a source, ending with { kind: "eof" }. */
export function tokenize(source) {
    const tokens = [];
    let at = 0;
    let line = 1;
    const match = (pattern) => {
        pattern.lastIndex = at;
        const found = pattern.exec(source);
        return found === null ? null : found[0];
    };
    while (at < source.length) {
        const character = source[at];
        if (character === "\n") {
            line++;
            at++;
            continue;
        }
        if (/\s/.test(character)) {
            at++;
            continue;
        }
        if (source.startsWith("//", at)) {
            const end = source.indexOf("\n", at);
            at = end === -1 ? source.length : end;
            continue;
        }
        if (source.startsWith("/*", at)) {
            const end = source.indexOf("*/", at + 2);
            if (end === -1) {
                throw new WgslError("A block comment is not closed.", line);
            }
            line += source.slice(at, end).split("\n").length - 1;
            at = end + 2;
            continue;
        }
        if (/[0-9]/.test(character) || (character === "." && /[0-9]/.test(source[at + 1] ?? ""))) {
            const text = match(FLOAT) ?? match(INTEGER);
            tokens.push(numberToken(text, line));
            at += text.length;
            continue;
        }
        const word = match(IDENTIFIER);
        if (word !== null && word !== "_") {
            tokens.push({ "kind": "identifier", "text": word, line });
            at += word.length;
            continue;
        }
        const punctuation = PUNCTUATION.find((text) => source.startsWith(text, at));
        if (punctuation === undefined) {
            throw new WgslError(`Unexpected character "${character}".`, line);
        }
        tokens.push({ "kind": "punctuation", "text": punctuation, line });
        at += punctuation.length;
    }
    tokens.push({ "kind": "eof", "text": "end of source", line });
    return tokens;
}
