// The streaming decoders, for text that is written token by token (generate()'s onToken): push()
// takes a token, or the tokens of a step, and returns the text that became complete with it.
// Byte-pair tokens are bytes, and a character's bytes may be spread over several tokens: the bytes
// of a character that is not whole yet are held back until the rest arrives. flush() returns
// what is still held at the end (U+FFFD for a character that never became whole).

// What push() is given, as ids: a number, null (a prompt that has ended: nothing), or several.
const idsOf = (written) => (written === null || written === undefined ? [] : typeof written === "number" ? [written] : Array.from(written).filter((id) => id !== null));

/** A decoder of tokens that are bytes; `bytesOf(id)` gives a token's (empty to pass it over). */
export class ByteStream {
    #bytesOf;
    // ignoreBOM: U+FEFF at the start is text like any other.
    #decoder = new TextDecoder("utf-8", { "ignoreBOM": true });

    constructor(bytesOf) {
        this.#bytesOf = bytesOf;
    }

    push(written) {
        let text = "";
        for (const id of idsOf(written)) {
            text += this.#decoder.decode(this.#bytesOf(id), { "stream": true });
        }
        return text;
    }

    flush() {
        return this.#decoder.decode();
    }
}

/** A decoder of tokens that are text; `textOf(id, first)` gives a token's, `first` for the first. */
export class TextStream {
    #textOf;
    #first = true;

    constructor(textOf) {
        this.#textOf = textOf;
    }

    push(written) {
        let text = "";
        for (const id of idsOf(written)) {
            const piece = this.#textOf(id, this.#first);
            if (piece !== null) {
                text += piece;
                this.#first = false;
            }
        }
        return text;
    }

    flush() {
        this.#first = true;
        return "";
    }
}
