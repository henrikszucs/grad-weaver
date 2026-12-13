// A cursor over the bytes of one HDF5 structure: little-endian numbers of 1 to 8 bytes (an 8-byte
// one as a Number, refused past 2^53), addresses and lengths of the file's sizes (an address of
// all ones is "undefined": null), signatures, and the bytes of a part. Every read is checked
// against the structure's end; a view's own offset in its buffer is kept (a Node Buffer's part
// shares a larger buffer).

import { damagedFile } from "../limits.js";

/** The error of an HDF5 file whose structures are not what they should be. */
export const damagedHdf5 = (what, Type = TypeError) => damagedFile("HDF5 file", what, Type);

export class Cursor {
    /** `bytes` of a structure, `sizes` { offset, length } (the file's), `at` where reading starts. */
    constructor(bytes, sizes, at = 0) {
        this.bytes = bytes;
        this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        this.sizes = sizes;
        this.at = at;
    }

    get left() {
        return this.bytes.length - this.at;
    }

    #need(count) {
        if (this.at + count > this.bytes.length) {
            throw damagedHdf5("a structure goes past its end", RangeError);
        }
        const at = this.at;
        this.at += count;
        return at;
    }

    u8() {
        return this.view.getUint8(this.#need(1));
    }

    u16() {
        return this.view.getUint16(this.#need(2), true);
    }

    u32() {
        return this.view.getUint32(this.#need(4), true);
    }

    /** An unsigned number of `size` bytes (1, 2, 4 or 8); null for all ones where `undefinedAllowed`. */
    uint(size, undefinedAllowed = false) {
        const at = this.#need(size);
        if (size < 8) {
            let value = 0;
            for (let index = size - 1; index >= 0; index--) {
                value = value * 256 + this.view.getUint8(at + index);
            }
            return undefinedAllowed && value === 2 ** (8 * size) - 1 ? null : value;
        }
        const value = this.view.getBigUint64(at, true);
        if (value === 0xffffffffffffffffn && undefinedAllowed) {
            return null;
        }
        if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
            throw damagedHdf5(`a number is ${value}, beyond what can be read`, RangeError);
        }
        return Number(value);
    }

    /** An address of the file (null where undefined). */
    address() {
        return this.uint(this.sizes.offset, true);
    }

    /** A length of the file. */
    length() {
        return this.uint(this.sizes.length);
    }

    skip(count) {
        this.#need(count);
        return this;
    }

    /** The next `count` bytes, as a view. */
    take(count) {
        const at = this.#need(count);
        return this.bytes.subarray(at, at + count);
    }

    /** Checks that the next bytes are `signature` (text). */
    signature(signature, what) {
        const found = new TextDecoder().decode(this.take(signature.length));
        if (found !== signature) {
            throw damagedHdf5(`${what} does not start with "${signature}"`);
        }
    }

    /** Moves to the next multiple of `size` from `origin`. */
    align(size, origin = 0) {
        const past = (this.at - origin) % size;
        return past === 0 ? this : this.skip(Math.min(size - past, this.left));
    }
}
