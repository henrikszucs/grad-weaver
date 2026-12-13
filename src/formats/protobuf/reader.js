// Reading protobuf's wire format: the fields of a message, each { field, wire, value } in the order
// of the bytes, `value` a varint as a Number (a BigInt beyond 2^53), fixed 32 or 64 bits as their
// DataView offset, or a length-delimited field as { start, end } into the bytes (a string, bytes, a
// nested message, packed numbers), which nothing is copied out of until a reader asks. Every length
// is checked against the bytes; unknown fields are the caller's to pass over, as protobuf requires.

import { damagedFile } from "../limits.js";

const KIND = "protobuf message";

/** The fields of the message in `bytes` from `start` to `end`: an array of { field, wire, value }. */
export function fieldsOf(bytes, start = 0, end = bytes.length, kind = KIND) {
    const fields = [];
    let at = start;
    const varint = () => {
        let value = 0n;
        for (let shift = 0n; ; shift += 7n) {
            if (at >= end || shift > 63n) {
                throw damagedFile(kind, at >= end ? "a varint goes past its message's end" : "a varint is longer than 10 bytes", RangeError);
            }
            const byte = bytes[at++];
            value |= BigInt(byte & 0x7f) << shift;
            if (byte < 0x80) {
                return value;
            }
        }
    };
    const number = (value) => (value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : value);
    while (at < end) {
        const header = varint();
        const field = Number(header >> 3n);
        const wire = Number(header & 7n);
        if (wire === 0) {
            fields.push({ field, wire, "value": number(varint()) });
        } else if (wire === 1 || wire === 5) {
            const length = wire === 1 ? 8 : 4;
            if (at + length > end) {
                throw damagedFile(kind, `field ${field} goes past its message's end`, RangeError);
            }
            fields.push({ field, wire, "value": at });
            at += length;
        } else if (wire === 2) {
            const length = varint();
            if (length > BigInt(end - at)) {
                throw damagedFile(kind, `field ${field} is ${length} bytes long, past its message's end`, RangeError);
            }
            fields.push({ field, wire, "value": { "start": at, "end": at + Number(length) } });
            at += Number(length);
        } else {
            throw damagedFile(kind, `field ${field} has wire type ${wire}, which is not read`);
        }
    }
    return fields;
}

/** The varints of a packed repeated field ({ start, end }), as Numbers (BigInts beyond 2^53). */
export function packedOf(bytes, { start, end }, kind = KIND) {
    const values = [];
    let at = start;
    while (at < end) {
        let value = 0n;
        for (let shift = 0n; ; shift += 7n) {
            if (at >= end || shift > 63n) {
                throw damagedFile(kind, "a packed varint goes past its field's end", RangeError);
            }
            const byte = bytes[at++];
            value |= BigInt(byte & 0x7f) << shift;
            if (byte < 0x80) {
                break;
            }
        }
        values.push(value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : value);
    }
    return values;
}

/** A signed int64 of a varint read as unsigned (a Number or BigInt). */
export const signed64 = (value) => {
    const signedValue = BigInt.asIntN(64, BigInt(value));
    return signedValue >= BigInt(Number.MIN_SAFE_INTEGER) && signedValue <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(signedValue) : signedValue;
};

/** The text of a length-delimited field ({ start, end }), UTF-8. */
export const textOf = (bytes, { start, end }) => new TextDecoder("utf-8", { "fatal": false }).decode(bytes.subarray(start, end));
