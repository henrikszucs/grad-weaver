// The binary encoding of WebAssembly modules: LEB128 integers, little-endian floats, names,
// vectors and sections, as the specification's "Binary Format" chapter defines them. Every
// function returns an array of byte values, so that callers can concatenate them.

// The value types and their bytes.
export const VALUE_TYPES = new Map([
    ["i32", 0x7f],
    ["i64", 0x7e],
    ["f32", 0x7d],
    ["f64", 0x7c],
    ["v128", 0x7b]
]);

// The block type of a block without a result.
export const EMPTY_BLOCK = 0x40;

// The section ids the assembler writes, in the order the binary format requires.
export const SECTIONS = { "type": 1, "import": 2, "function": 3, "export": 7, "code": 10 };

// An unsigned integer from 0 to 2^32 - 1.
export function unsigned(value) {
    const bytes = [];
    let rest = value >>> 0;
    do {
        const byte = rest & 0x7f;
        rest >>>= 7;
        bytes.push(rest === 0 ? byte : byte | 0x80);
    } while (rest !== 0);
    return bytes;
}

// A signed 32-bit integer (a value from -2^31 to 2^31 - 1).
export function signed(value) {
    const bytes = [];
    let rest = value | 0;
    for (;;) {
        const byte = rest & 0x7f;
        rest >>= 7;
        const done = (rest === 0 && (byte & 0x40) === 0) || (rest === -1 && (byte & 0x40) !== 0);
        bytes.push(done ? byte : byte | 0x80);
        if (done) {
            return bytes;
        }
    }
}

// The bytes of a typed array, little-endian on every machine (DataView writes them so).
function bytesOf(size, write) {
    const view = new DataView(new ArrayBuffer(size));
    write(view);
    return Array.from(new Uint8Array(view.buffer));
}

// A float32 or float64 given by its bits: a 32-bit integer, or a BigInt of 64 bits.
export function float32Bits(bits) {
    return bytesOf(4, (view) => view.setUint32(0, bits >>> 0, true));
}

export function float64Bits(bits) {
    return bytesOf(8, (view) => view.setBigUint64(0, BigInt.asUintN(64, bits), true));
}

// 16 bytes, given as lanes of `size` bytes each (1, 2, 4 or 8), as numbers or BigInts.
export function lanes(size, values) {
    return bytesOf(16, (view) => {
        values.forEach((value, index) => {
            const at = index * size;
            if (size === 1) {
                view.setUint8(at, Number(value) & 0xff);
            } else if (size === 2) {
                view.setUint16(at, Number(value) & 0xffff, true);
            } else if (size === 4) {
                view.setUint32(at, Number(value) >>> 0, true);
            } else {
                view.setBigUint64(at, BigInt.asUintN(64, BigInt(value)), true);
            }
        });
    });
}

// A name: its UTF-8 bytes, after their length.
export function name(text) {
    const bytes = new TextEncoder().encode(text);
    return [...unsigned(bytes.length), ...bytes];
}

// A vector: the number of items, then each item's bytes.
export function vector(items) {
    return [...unsigned(items.length), ...items.flat()];
}

// A section: its id, then the length of its contents, then the contents.
export function section(id, contents) {
    return [id, ...unsigned(contents.length), ...contents];
}
