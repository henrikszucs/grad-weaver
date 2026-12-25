// The text forms of pickle's protocol 0, which every later protocol may still hold: a line of bytes
// up to "\n", the integers of INT and LONG and the float of FLOAT written in decimal, the string of
// STRING as Python 2 wrote its repr (in quotes, with escapes), and the str of UNICODE in
// raw-unicode-escape (Latin-1, but \uXXXX and \UXXXXXXXX).

import { damagedFile } from "../limits.js";

const KIND = "pickle";

/** The line of `bytes` from `at` up to "\n", as Latin-1 text, and where the next begins: { text, next }. */
export function lineAt(bytes, at, end, what) {
    let stop = at;
    while (stop < end && bytes[stop] !== 0x0a) {
        stop++;
    }
    if (stop >= end) {
        throw new RangeError(`The pickle ends in ${what}; it is truncated.`);
    }
    let text = "";
    for (let index = at; index < stop; index += 8192) {
        text += String.fromCharCode(...bytes.subarray(index, Math.min(stop, index + 8192)));
    }
    return { text, "next": stop + 1 };
}

/** The integer of INT or LONG ("123", "-4", "5L"): a number, or a BigInt beyond 2^53. */
export function integerOf(text, what) {
    const digits = text.endsWith("L") ? text.slice(0, -1) : text;
    if (!/^[+-]?\d+$/.test(digits)) {
        throw damagedFile(KIND, `${what} is not an integer: ${JSON.stringify(text.slice(0, 40))}`);
    }
    const value = BigInt(digits);
    return value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : value;
}

/** The float of FLOAT, as Python's repr wrote it ("0.5", "1e+300", "inf", "nan"). */
export function floatOf(text) {
    const special = { "inf": Infinity, "-inf": -Infinity, "nan": NaN, "-nan": NaN };
    if (Object.hasOwn(special, text)) {
        return special[text];
    }
    const value = Number(text);
    if (text.trim() === "" || Number.isNaN(value)) {
        throw damagedFile(KIND, `FLOAT is not a number: ${JSON.stringify(text.slice(0, 40))}`);
    }
    return value;
}

const ESCAPES = { "n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", "\"": "\"", "a": "\x07", "b": "\b", "f": "\f", "v": "\v", "\n": "" };

/** The string of STRING: Python 2's repr of a str, in quotes, its escapes undone (as Latin-1). */
export function quotedOf(text) {
    const quote = text[0];
    if (text.length < 2 || (quote !== "'" && quote !== "\"") || text.at(-1) !== quote) {
        throw damagedFile(KIND, "STRING is not in quotes");
    }
    const inner = text.slice(1, -1);
    let result = "";
    for (let index = 0; index < inner.length; index++) {
        const character = inner[index];
        if (character !== "\\") {
            result += character;
            continue;
        }
        const next = inner[++index];
        if (next in ESCAPES) {
            result += ESCAPES[next];
        } else if (next === "x" && /^[0-9a-fA-F]{2}$/.test(inner.slice(index + 1, index + 3))) {
            result += String.fromCharCode(parseInt(inner.slice(index + 1, index + 3), 16));
            index += 2;
        } else if (/^[0-7]$/.test(next)) {
            const octal = /^[0-7]{1,3}/.exec(inner.slice(index))[0];
            result += String.fromCharCode(parseInt(octal, 8) & 0xff);
            index += octal.length - 1;
        } else {
            result += `\\${next ?? ""}`;
        }
    }
    return result;
}

/** The str of UNICODE: Latin-1, with \uXXXX and \UXXXXXXXX for the other characters. */
export function rawUnicodeOf(text) {
    return text.replace(/\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})/g, (_, short, long) => {
        const code = parseInt(short ?? long, 16);
        if (code > 0x10ffff) {
            throw damagedFile(KIND, `UNICODE has the code point ${code}, beyond Unicode's`, RangeError);
        }
        return String.fromCodePoint(code);
    });
}
