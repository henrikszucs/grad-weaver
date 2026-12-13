// Writing a pickle of protocol 2, as torch.save writes its data.pkl: what a state dict and its
// tensors need, the values of values.js. Every object is memoized when first written and fetched
// (BINGET) where it is met again, so that a value shared twice is written once; a list or a dict is
// memoized before its items, so that it may hold itself, as in Python. Refused: what protocol 2
// cannot hold as such (bytes, sets, keyword arguments) and a tuple or call that holds itself.

import { PickleCall, PickleGlobal, PicklePersistent, PickleTuple } from "./values.js";

const encoder = new TextEncoder();
// Items per APPENDS or SETITEMS, as Python's pickler batches them.
const BATCH = 1000;

// A buffer of bytes that grows as it is written.
function output() {
    let bytes = new Uint8Array(1024);
    let length = 0;
    const room = (count) => {
        if (length + count > bytes.length) {
            const grown = new Uint8Array(Math.max(bytes.length * 2, length + count));
            grown.set(bytes.subarray(0, length));
            bytes = grown;
        }
    };
    return {
        byte(...values) {
            room(values.length);
            values.forEach((value) => {
                bytes[length++] = value;
            });
        },
        bytes(values) {
            room(values.length);
            bytes.set(values, length);
            length += values.length;
        },
        number(write, size, value) {
            room(size);
            write(new DataView(bytes.buffer, length, size), value);
            length += size;
        },
        result: () => bytes.slice(0, length)
    };
}

// The bytes of a little-endian two's complement integer, as few as hold it (LONG1, LONG4).
function longBytes(value) {
    const result = [];
    let rest = BigInt(value);
    for (;;) {
        const byte = Number(rest & 0xffn);
        result.push(byte);
        rest >>= 8n;
        if ((rest === 0n && byte < 0x80) || (rest === -1n && byte >= 0x80)) {
            return Uint8Array.from(result);
        }
    }
}

/** The pickle of `value` (see values.js), protocol 2, as a Uint8Array. */
export function writePickle(value) {
    const out = output();
    const memo = new Map();
    const open = new Set();
    const remember = (object) => {
        const key = memo.size;
        memo.set(object, key);
        if (key < 256) {
            out.byte(0x71, key); // BINPUT
        } else {
            out.byte(0x72); // LONG_BINPUT
            out.number((view, n) => view.setUint32(0, n, true), 4, key);
        }
    };
    const batches = (items, write, opcode) => {
        for (let start = 0; start < items.length; start += BATCH) {
            out.byte(0x28); // MARK
            items.slice(start, start + BATCH).forEach(write);
            out.byte(opcode);
        }
    };
    const write = (item) => {
        if (item === null || item === undefined) {
            out.byte(0x4e); // NONE
        } else if (typeof item === "boolean") {
            out.byte(item ? 0x88 : 0x89);
        } else if (typeof item === "number" && Number.isInteger(item) && !Object.is(item, -0) && Number.isSafeInteger(item)) {
            if (item >= 0 && item < 256) {
                out.byte(0x4b, item); // BININT1
            } else if (item >= 0 && item < 65536) {
                out.byte(0x4d, item & 0xff, item >> 8); // BININT2
            } else if (item >= -(2 ** 31) && item < 2 ** 31) {
                out.byte(0x4a); // BININT
                out.number((view, n) => view.setInt32(0, n, true), 4, item);
            } else {
                const bytes = longBytes(item);
                out.byte(0x8a, bytes.length); // LONG1
                out.bytes(bytes);
            }
        } else if (typeof item === "number") {
            out.byte(0x47); // BINFLOAT, big-endian
            out.number((view, n) => view.setFloat64(0, n, false), 8, item);
        } else if (typeof item === "bigint") {
            // As Python's pickler: LONG1 below 256 bytes (torch.save's magic number is one), LONG4 above.
            const bytes = longBytes(item);
            if (bytes.length < 256) {
                out.byte(0x8a, bytes.length); // LONG1
            } else {
                out.byte(0x8b); // LONG4
                out.number((view, n) => view.setUint32(0, n, true), 4, bytes.length);
            }
            out.bytes(bytes);
        } else if (typeof item === "string") {
            const bytes = encoder.encode(item);
            out.byte(0x58); // BINUNICODE
            out.number((view, n) => view.setUint32(0, n, true), 4, bytes.length);
            out.bytes(bytes);
        } else if (memo.has(item)) {
            const key = memo.get(item);
            if (key < 256) {
                out.byte(0x68, key); // BINGET
            } else {
                out.byte(0x6a); // LONG_BINGET
                out.number((view, n) => view.setUint32(0, n, true), 4, key);
            }
        } else if (open.has(item)) {
            throw new TypeError("A tuple or a call that holds itself cannot be pickled.");
        } else if (Array.isArray(item)) {
            out.byte(0x5d); // EMPTY_LIST
            remember(item);
            batches(item, write, 0x65); // APPENDS
        } else if (item instanceof Map) {
            out.byte(0x7d); // EMPTY_DICT
            remember(item);
            batches([...item].flat(), write, 0x75); // SETITEMS
        } else if (item instanceof PickleTuple) {
            open.add(item);
            const { items } = item;
            if (items.length <= 3) {
                items.forEach(write);
                out.byte([0x29, 0x85, 0x86, 0x87][items.length]); // EMPTY_TUPLE, TUPLE1, TUPLE2, TUPLE3
            } else {
                out.byte(0x28); // MARK
                items.forEach(write);
                out.byte(0x74); // TUPLE
            }
            open.delete(item);
            remember(item);
        } else if (item instanceof PickleGlobal) {
            out.byte(0x63); // GLOBAL
            out.bytes(encoder.encode(`${item.module}\n${item.name}\n`));
            remember(item);
        } else if (item instanceof PicklePersistent) {
            write(item.id);
            out.byte(0x51); // BINPERSID
        } else if (item instanceof PickleCall) {
            if (item.kwargs !== null) {
                throw new TypeError("A call with keyword arguments needs protocol 4; protocol 2 is written.");
            }
            open.add(item);
            write(item.callee);
            write(new PickleTuple(item.args));
            out.byte(0x52); // REDUCE
            open.delete(item);
            remember(item);
            if (item.items.length > 0) {
                batches(item.items, write, 0x65); // APPENDS
            }
            if (item.entries.length > 0) {
                batches(item.entries.flat(), write, 0x75); // SETITEMS
            }
            if (item.state !== undefined) {
                write(item.state);
                out.byte(0x62); // BUILD
            }
        } else {
            throw new TypeError(`A pickle of protocol 2 is written of None, booleans, numbers, strings, lists, dicts, tuples, globals, calls and persistent ids; this is a ${item?.constructor?.name ?? typeof item}.`);
        }
    };
    out.byte(0x80, 2); // PROTO 2
    write(value);
    out.byte(0x2e); // STOP
    return out.result();
}
