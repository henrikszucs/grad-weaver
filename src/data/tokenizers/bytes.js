// The 256 bytes as GPT-2 writes them: each byte as one printable character, so that a vocabulary
// file holds no spaces and no control characters. A byte that is printable in Latin-1 is its own
// character; the others (0 to 32, 127 to 160, 173) follow from U+0100 on, in order, so that the
// space is "Ġ" (U+0120) and the line feed "Ċ" (U+010A). CLIP's vocabulary uses the same characters.

/** The character of each byte, by byte. */
export const BYTE_CHARACTERS = (() => {
    const printable = (byte) => (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
    const characters = [];
    let next = 256;
    for (let byte = 0; byte < 256; byte++) {
        characters.push(String.fromCharCode(printable(byte) ? byte : next++));
    }
    return characters;
})();

const BYTE_OF = new Map(BYTE_CHARACTERS.map((character, byte) => [character, byte]));

const ENCODER = new TextEncoder();

/**
 * The bytes a token stands for: those of its characters where each is a byte's character, and
 * otherwise (an added token of other characters) null.
 */
export function bytesOfToken(token) {
    const bytes = new Uint8Array(token.length);
    for (let index = 0; index < token.length; index++) {
        const byte = BYTE_OF.get(token[index]);
        if (byte === undefined) {
            return null;
        }
        bytes[index] = byte;
    }
    return bytes;
}

/** The UTF-8 bytes of a text; a lone surrogate becomes U+FFFD, as everywhere. */
export const utf8 = (text) => ENCODER.encode(text);
