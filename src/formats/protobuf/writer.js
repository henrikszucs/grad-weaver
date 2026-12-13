// Writing protobuf's wire format (https://protobuf.dev/programming-guides/encoding/): a message is
// its fields one after another, each a key (field number and wire type) and its value: a varint
// (ints, bools, enums; a negative int64 as its 64-bit two's complement), fixed 32 or 64 bits
// (float, double), or a length and bytes (strings, bytes, nested messages, packed repeated
// numbers). A message is built as a list of byte parts with its length, so that a tensor's bytes go
// into it without a copy, and is written out at the end (bytesOf(), partsOf()).

const encoder = new TextEncoder();

// The bytes of a varint of a non-negative BigInt below 2^64.
function varintBytes(value) {
    let rest = BigInt.asUintN(64, BigInt(value));
    const bytes = [];
    while (rest >= 0x80n) {
        bytes.push(Number(rest & 0x7fn) | 0x80);
        rest >>= 7n;
    }
    bytes.push(Number(rest));
    return Uint8Array.from(bytes);
}

const part = (bytes) => ({ "length": bytes.length, "parts": [bytes] });
const key = (field, wire) => varintBytes((BigInt(field) << 3n) | BigInt(wire));

/** A message of `fields` (what the functions below make), in order; nulls are left out. */
export function message(...fields) {
    const present = fields.filter((field) => field !== null);
    return { "length": present.reduce((sum, field) => sum + field.length, 0), "parts": present.flatMap((field) => field.parts) };
}

/** A varint field: an int, a bool or an enum (a negative int as int64 does it). */
export const varint = (field, value) => message(part(key(field, 0)), part(varintBytes(typeof value === "boolean" ? Number(value) : value)));

/** A float field (fixed 32 bits). */
export function float32(field, value) {
    const bytes = new Uint8Array(4);
    new DataView(bytes.buffer).setFloat32(0, value, true);
    return message(part(key(field, 5)), part(bytes));
}

/** A double field (fixed 64 bits). */
export function float64(field, value) {
    const bytes = new Uint8Array(8);
    new DataView(bytes.buffer).setFloat64(0, value, true);
    return message(part(key(field, 1)), part(bytes));
}

/** A length-delimited field of bytes (a Uint8Array, kept as it is) or of a message. */
export function bytesField(field, value) {
    const body = value instanceof Uint8Array ? part(value) : value;
    return message(part(key(field, 2)), part(varintBytes(body.length)), body);
}

/** A string field, UTF-8. */
export const string = (field, value) => bytesField(field, encoder.encode(value));

/** A packed repeated field of varints (ints). */
export const packed = (field, values) => bytesField(field, message(...values.map((value) => part(varintBytes(value)))));

/** The bytes of a message, in one buffer. */
export function bytesOf(built) {
    const bytes = new Uint8Array(built.length);
    let at = 0;
    for (const piece of built.parts) {
        bytes.set(piece, at);
        at += piece.length;
    }
    return bytes;
}

/** The bytes of a message in chunks of at most `size`, a generator. */
export function* partsOf(built, size = 16 * 1024 * 1024) {
    let chunk = [];
    let length = 0;
    for (const piece of built.parts) {
        chunk.push(piece);
        length += piece.length;
        if (length >= size) {
            yield bytesOf({ length, "parts": chunk });
            chunk = [];
            length = 0;
        }
    }
    if (length > 0) {
        yield bytesOf({ length, "parts": chunk });
    }
}
