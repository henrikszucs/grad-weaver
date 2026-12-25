// Reading a pickle (Python's pickle module, protocols 0 to 5) as a stack machine with no calls: a
// global is never looked up but becomes a name (PickleGlobal), and a call of anything (REDUCE,
// NEWOBJ, BUILD) a record of what was asked for (PickleCall), so that nothing a file holds can run,
// whatever it holds (values.js). The memo keeps references, never copies: a pickle that shares an
// object a thousand times holds it once, and one that makes a cycle (BUILD or SETITEMS on a
// memoized object) makes a cycle of references, which a walk over the values must expect. Read in
// time linear in its bytes, which are held to the structure limit; MARKs nest at most MARK_LIMIT
// deep.

import { damagedFile, STRUCTURE_LIMIT } from "../limits.js";
import { floatOf, integerOf, lineAt, quotedOf, rawUnicodeOf } from "./text.js";
import { append, kindOf, PickleCall, PickleGlobal, PicklePersistent, PickleTuple, setItems } from "./values.js";

const KIND = "pickle";

/** The most MARKs open at once. */
export const MARK_LIMIT = 10_000;

const utf8 = new TextDecoder("utf-8", { "fatal": false });
const latin1 = (bytes) => Array.from(bytes, (byte) => String.fromCharCode(byte)).join("");

// A little-endian two's complement integer of `bytes`: a number, or a BigInt beyond 2^53. Read
// through its hexadecimal digits, which takes time linear in the bytes (shifting a BigInt byte by
// byte takes their square).
function longOf(bytes) {
    let digits = "";
    for (let index = bytes.length - 1; index >= 0; index--) {
        digits += bytes[index].toString(16).padStart(2, "0");
    }
    let value = BigInt(`0x${digits || "0"}`);
    if (bytes.length > 0 && bytes[bytes.length - 1] >= 0x80) {
        value -= 1n << BigInt(8 * bytes.length);
    }
    return value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : value;
}

/**
 * Reads the pickle in `bytes` from `offset` up to its STOP: resolves to { value, end }, `end` the
 * position after STOP (where, in PyTorch's files before version 1.6, the next pickle starts).
 */
export function readPickle(bytes, { offset = 0 } = {}) {
    const end = Math.min(bytes.length, offset + STRUCTURE_LIMIT + 1);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let at = offset;
    let stack = [];
    const marks = [];
    const memo = new Map();

    const need = (count, what) => {
        if (count < 0) {
            throw damagedFile(KIND, `${what} has a negative length`, RangeError);
        }
        if (at + count > end) {
            throw at + count > bytes.length
                ? new RangeError(`The pickle ends in ${what}; it is truncated.`)
                : damagedFile(KIND, `it is longer than the ${STRUCTURE_LIMIT} bytes a pickle may be`, RangeError);
        }
        const start = at;
        at += count;
        return start;
    };
    const take = (count, what) => bytes.subarray(need(count, what), at);
    const u8 = (what) => bytes[need(1, what)];
    const u16 = (what) => view.getUint16(need(2, what), true);
    const u32 = (what) => view.getUint32(need(4, what), true);
    const u64 = (what) => {
        const value = view.getBigUint64(need(8, what), true);
        if (value > BigInt(end - at)) {
            throw new RangeError(`The pickle ends in ${what}; it is truncated.`);
        }
        return Number(value);
    };
    const line = (what) => {
        const { text, next } = lineAt(bytes, at, end, what);
        at = next;
        return text;
    };
    // Pushes onto the stack as it is once `value` is made: an argument that closes a MARK (TUPLE,
    // LIST, DICT, INST) changes which stack that is, after `stack.push` would have been looked up.
    const push = (value) => stack.push(value);
    const pop = (what) => {
        if (stack.length === 0) {
            throw damagedFile(KIND, `${what} finds nothing on the stack`);
        }
        return stack.pop();
    };
    const top = (what) => {
        if (stack.length === 0) {
            throw damagedFile(KIND, `${what} finds nothing on the stack`);
        }
        return stack[stack.length - 1];
    };
    const mark = () => {
        if (marks.length >= MARK_LIMIT) {
            throw damagedFile(KIND, `it opens more than ${MARK_LIMIT} MARKs at once`, RangeError);
        }
        marks.push(stack);
        stack = [];
    };
    const popMark = (what) => {
        if (marks.length === 0) {
            throw damagedFile(KIND, `${what} finds no MARK`);
        }
        const items = stack;
        stack = marks.pop();
        return items;
    };
    const fetch = (key) => {
        if (!memo.has(key)) {
            throw damagedFile(KIND, `it asks for memo entry ${key}, which it never stored`);
        }
        return memo.get(key);
    };
    const store = (key) => memo.set(key, top("PUT"));
    const call = (callee, args, kwargs = null) => new PickleCall(callee, args instanceof PickleTuple ? args.items : [args], kwargs);
    const dictOf = (items) => {
        const dict = new Map();
        setItems(dict, items, "DICT");
        return dict;
    };

    for (;;) {
        const opcode = u8("its opcodes");
        switch (opcode) {
            case 0x80: { // PROTO
                const protocol = u8("PROTO");
                if (protocol > 5) {
                    throw new TypeError(`The pickle is of protocol ${protocol}; protocols 0 to 5 are read.`);
                }
                break;
            }
            case 0x95: u64("FRAME"); break; // FRAME: a length, which the bytes hold anyway
            case 0x2e: return { "value": pop("STOP"), "end": at }; // STOP
            case 0x28: mark(); break; // MARK
            case 0x30: if (stack.length > 0) { stack.pop(); } else { popMark("POP"); } break; // POP
            case 0x31: popMark("POP_MARK"); break;
            case 0x32: push(top("DUP")); break;
            case 0x4e: push(null); break; // NONE
            case 0x88: push(true); break; // NEWTRUE
            case 0x89: push(false); break; // NEWFALSE
            case 0x49: { // INT, and protocol 0's booleans
                const text = line("INT");
                push(text === "01" ? true : text === "00" ? false : integerOf(text, "INT"));
                break;
            }
            case 0x4a: push(view.getInt32(need(4, "BININT"), true)); break;
            case 0x4b: push(u8("BININT1")); break;
            case 0x4d: push(u16("BININT2")); break;
            case 0x4c: push(integerOf(line("LONG"), "LONG")); break;
            case 0x8a: push(longOf(take(u8("LONG1"), "LONG1"))); break;
            case 0x8b: push(longOf(take(u32("LONG4"), "LONG4"))); break;
            case 0x46: push(floatOf(line("FLOAT"))); break;
            case 0x47: push(new DataView(bytes.buffer, bytes.byteOffset + need(8, "BINFLOAT"), 8).getFloat64(0, false)); break;
            case 0x53: push(quotedOf(line("STRING"))); break;
            case 0x54: push(latin1(take(view.getInt32(need(4, "BINSTRING"), true), "BINSTRING"))); break;
            case 0x55: push(latin1(take(u8("SHORT_BINSTRING"), "SHORT_BINSTRING"))); break;
            case 0x56: push(rawUnicodeOf(line("UNICODE"))); break;
            case 0x58: push(utf8.decode(take(u32("BINUNICODE"), "BINUNICODE"))); break;
            case 0x8c: push(utf8.decode(take(u8("SHORT_BINUNICODE"), "SHORT_BINUNICODE"))); break;
            case 0x8d: push(utf8.decode(take(u64("BINUNICODE8"), "BINUNICODE8"))); break;
            case 0x42: push(take(u32("BINBYTES"), "BINBYTES").slice()); break;
            case 0x43: push(take(u8("SHORT_BINBYTES"), "SHORT_BINBYTES").slice()); break;
            case 0x8e: push(take(u64("BINBYTES8"), "BINBYTES8").slice()); break;
            case 0x96: push(take(u64("BYTEARRAY8"), "BYTEARRAY8").slice()); break;
            case 0x97: case 0x98: // NEXT_BUFFER, READONLY_BUFFER
                throw new TypeError("The pickle refers to out-of-band buffers (protocol 5), which a file does not hold.");
            case 0x29: push(new PickleTuple([])); break; // EMPTY_TUPLE
            case 0x74: push(new PickleTuple(popMark("TUPLE"))); break;
            case 0x85: push(new PickleTuple([pop("TUPLE1")])); break;
            case 0x86: { const b = pop("TUPLE2"); push(new PickleTuple([pop("TUPLE2"), b])); break; }
            case 0x87: { const c = pop("TUPLE3"); const b = pop("TUPLE3"); push(new PickleTuple([pop("TUPLE3"), b, c])); break; }
            case 0x5d: push([]); break; // EMPTY_LIST
            case 0x6c: push(popMark("LIST")); break;
            case 0x61: { const item = pop("APPEND"); append(top("APPEND"), [item], "APPEND"); break; }
            case 0x65: { const items = popMark("APPENDS"); append(top("APPENDS"), items, "APPENDS"); break; }
            case 0x7d: push(new Map()); break; // EMPTY_DICT
            case 0x64: push(dictOf(popMark("DICT"))); break;
            case 0x73: { const value = pop("SETITEM"); const key = pop("SETITEM"); setItems(top("SETITEM"), [key, value], "SETITEM"); break; }
            case 0x75: { const items = popMark("SETITEMS"); setItems(top("SETITEMS"), items, "SETITEMS"); break; }
            case 0x8f: push(new Set()); break; // EMPTY_SET
            case 0x90: { const items = popMark("ADDITEMS"); append(top("ADDITEMS"), items, "ADDITEMS"); break; }
            case 0x91: push(new Set(popMark("FROZENSET"))); break;
            case 0x63: { const module = line("GLOBAL"); push(new PickleGlobal(module, line("GLOBAL"))); break; }
            case 0x93: { // STACK_GLOBAL
                const name = pop("STACK_GLOBAL");
                const module = pop("STACK_GLOBAL");
                if (typeof module !== "string" || typeof name !== "string") {
                    throw damagedFile(KIND, "STACK_GLOBAL is not given two strings");
                }
                push(new PickleGlobal(module, name));
                break;
            }
            case 0x82: push(new PickleGlobal("copyreg extension", String(u8("EXT1")))); break;
            case 0x83: push(new PickleGlobal("copyreg extension", String(u16("EXT2")))); break;
            case 0x84: push(new PickleGlobal("copyreg extension", String(u32("EXT4")))); break;
            case 0x52: { const args = pop("REDUCE"); push(call(pop("REDUCE"), args)); break; }
            case 0x81: { const args = pop("NEWOBJ"); push(call(pop("NEWOBJ"), args)); break; }
            case 0x92: { // NEWOBJ_EX
                const kwargs = pop("NEWOBJ_EX");
                const args = pop("NEWOBJ_EX");
                push(call(pop("NEWOBJ_EX"), args, kwargs instanceof Map ? kwargs : null));
                break;
            }
            case 0x6f: { const items = popMark("OBJ"); push(new PickleCall(items[0], items.slice(1))); break; } // OBJ
            case 0x69: { // INST
                const module = line("INST");
                const name = line("INST");
                push(new PickleCall(new PickleGlobal(module, name), popMark("INST")));
                break;
            }
            case 0x62: { // BUILD
                const state = pop("BUILD");
                const target = top("BUILD");
                if (!(target instanceof PickleCall)) {
                    throw damagedFile(KIND, `BUILD sets the state of a ${kindOf(target)}`);
                }
                target.state = state;
                break;
            }
            case 0x50: push(new PicklePersistent(line("PERSID"))); break;
            case 0x51: push(new PicklePersistent(pop("BINPERSID"))); break;
            case 0x67: push(fetch(integerOf(line("GET"), "GET"))); break;
            case 0x68: push(fetch(u8("BINGET"))); break;
            case 0x6a: push(fetch(u32("LONG_BINGET"))); break;
            case 0x70: store(integerOf(line("PUT"), "PUT")); break;
            case 0x71: store(u8("BINPUT")); break;
            case 0x72: store(u32("LONG_BINPUT")); break;
            case 0x94: store(memo.size); break; // MEMOIZE
            default:
                throw damagedFile(KIND, `it has opcode 0x${opcode.toString(16).padStart(2, "0")} at byte ${at - 1 - offset}, which no protocol has`);
        }
    }
}
