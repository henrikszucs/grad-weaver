// Assembles a function body: instructions in folded form only, "(op immediates... operands...)",
// where each operand is a folded instruction too, emitted first (depth first, left to right),
// then the op. Structured control: "(block $label? (result T)? instr*)", the same for "loop",
// and "(if $label? (result T)? condition* (then instr*) (else instr*)?)". Labels are named or
// given as depths, innermost 0; the function body's own block has no name.

import { EMPTY_BLOCK, VALUE_TYPES, lanes, signed, unsigned, float32Bits, float64Bits } from "./encode.js";
import { readFloatBits, readInteger, readUnsigned } from "./numbers.js";
import { ELSE, END, INSTRUCTIONS } from "./opcodes.js";
import { position } from "./parse.js";

// The lane shapes of v128.const: bytes per lane, and whether lanes are floats.
const SHAPES = {
    "i8x16": { "size": 1 },
    "i16x8": { "size": 2 },
    "i32x4": { "size": 4 },
    "i64x2": { "size": 8 },
    "f32x4": { "size": 4, "float": true },
    "f64x2": { "size": 8, "float": true }
};

// Throws an error naming the function, and where in the text the node is.
export function fail(context, message, node) {
    throw new Error(`${message} in function ${context.label} (${position(node)})`);
}

// The immediates of one instruction, from items[at] on: [bytes, index after them].
function readImmediates(name, entry, items, at, context, node) {
    let index = at;
    const next = (what) => {
        const item = items[index];
        if (item?.atom === undefined) {
            fail(context, `Missing ${what} of "${name}"`, item ?? node);
        }
        index += 1;
        return item;
    };
    const invalid = (what, item) => fail(context, `Invalid ${what} "${item.atom}" of "${name}"`, item);
    const lane = (count) => {
        const item = next("lane index");
        const value = readUnsigned(item.atom);
        return value !== undefined && value < count ? value : invalid(`lane index (below ${count})`, item);
    };
    const reference = (what, names, count) => {
        const item = next(what);
        const value = item.atom.startsWith("$") ? names.get(item.atom) : readUnsigned(item.atom);
        if (value === undefined || value >= count) {
            fail(context, `Unknown ${what} "${item.atom}" of "${name}"`, item);
        }
        return unsigned(value);
    };
    const memarg = () => {
        let offset = 0;
        let align = entry.align;
        if (items[index]?.atom?.startsWith("offset=")) {
            offset = readUnsigned(items[index].atom.slice(7)) ?? invalid("offset", items[index]);
            index += 1;
        }
        if (items[index]?.atom?.startsWith("align=")) {
            const bytes = readUnsigned(items[index].atom.slice(6));
            align = Math.log2(bytes);
            if (!Number.isInteger(align)) {
                invalid("alignment (a power of two)", items[index]);
            }
            index += 1;
        }
        return [...unsigned(align), ...unsigned(offset)];
    };
    const literal = (kind) => {
        const item = next(`${kind} value`);
        const value = kind.startsWith("f") ? readFloatBits(item.atom, Number(kind.slice(1))) : readInteger(item.atom, 32);
        return value ?? invalid(`${kind} value`, item);
    };
    let bytes;
    switch (entry.immediates) {
        case "none":
            bytes = [];
            break;
        case "local":
            bytes = reference("local", context.locals, context.localCount);
            break;
        case "function":
            bytes = reference("function", context.functions, context.functionCount);
            break;
        case "label": {
            const item = next("label");
            const { labels } = context;
            // By name, the innermost label of that name; by depth, up to the function's own block.
            const depth = item.atom.startsWith("$")
                ? (labels.includes(item.atom) ? labels.length - 1 - labels.lastIndexOf(item.atom) : undefined)
                : readUnsigned(item.atom);
            if (depth === undefined || depth > labels.length) {
                fail(context, `Label "${item.atom}" of "${name}" is not in scope`, item);
            }
            bytes = unsigned(depth);
            break;
        }
        case "i32":
            bytes = signed(Number(literal("i32")));
            break;
        case "f32":
            bytes = float32Bits(Number(literal("f32")));
            break;
        case "f64":
            bytes = float64Bits(literal("f64"));
            break;
        case "memarg":
            bytes = memarg();
            break;
        case "memarg-lane":
            bytes = [...memarg(), lane(entry.lanes)];
            break;
        case "lane":
            bytes = [lane(entry.lanes)];
            break;
        case "shuffle":
            bytes = Array.from({ "length": 16 }, () => lane(32));
            break;
        case "v128": {
            const shapeItem = next("lane shape");
            const shape = SHAPES[shapeItem.atom] ?? invalid("lane shape", shapeItem);
            const values = Array.from({ "length": 16 / shape.size }, () => {
                const item = next(`${shapeItem.atom} lane value`);
                const bits = shape.size * 8;
                const value = shape.float ? readFloatBits(item.atom, bits) : readInteger(item.atom, bits);
                return value ?? invalid(`${shapeItem.atom} lane value`, item);
            });
            bytes = lanes(shape.size, values);
            break;
        }
        default:
            throw new Error(`Unknown kind of immediates "${entry.immediates}"`);
    }
    return [bytes, index];
}

// A block type, "(result T)" or nothing, from items[at]: [byte, index after it].
function readBlockType(items, at, context) {
    const item = items[at];
    if (item?.list?.[0]?.atom !== "result") {
        return [EMPTY_BLOCK, at];
    }
    const types = item.list.slice(1);
    if (types.length > 1) {
        fail(context, "A block may have at most one result", item);
    }
    if (types.length === 0) {
        return [EMPTY_BLOCK, at + 1];
    }
    const type = VALUE_TYPES.get(types[0].atom);
    if (type === undefined) {
        fail(context, `Unknown value type "${types[0].atom ?? types[0].string}"`, types[0]);
    }
    return [type, at + 1];
}

// block, loop and if, into `out`.
function compileBlock(name, entry, node, context, out) {
    const items = node.list;
    let index = 1;
    const label = items[index]?.atom?.startsWith("$") ? items[index].atom : null;
    index += label === null ? 0 : 1;
    const [type, bodyAt] = readBlockType(items, index, context);
    let body = items.slice(bodyAt);
    let otherwise = null;
    if (name === "if") {
        const then = body.findIndex((item) => item.list?.[0]?.atom === "then");
        if (then === -1) {
            fail(context, "Missing \"(then ...)\" of \"if\"", node);
        }
        const rest = body.slice(then + 1);
        if (rest.length > 1 || (rest.length === 1 && rest[0].list?.[0]?.atom !== "else")) {
            fail(context, "Unexpected instruction after \"(then ...)\" of \"if\"", rest.at(-1));
        }
        body.slice(0, then).forEach((condition) => compileInstruction(condition, context, out));
        otherwise = rest.length === 1 ? rest[0].list.slice(1) : null;
        body = body[then].list.slice(1);
    }
    out.push(...entry.code, type);
    context.labels.push(label);
    body.forEach((item) => compileInstruction(item, context, out));
    if (otherwise !== null) {
        out.push(ELSE);
        otherwise.forEach((item) => compileInstruction(item, context, out));
    }
    context.labels.pop();
    out.push(END);
}

// One folded instruction, with its operands, into `out` (an array of bytes).
export function compileInstruction(node, context, out) {
    if (node.list === undefined) {
        fail(context, `Expected a folded instruction "(...)", not "${node.atom ?? node.string}"`, node);
    }
    const name = node.list[0]?.atom;
    if (name === undefined) {
        fail(context, "Expected an instruction after \"(\"", node);
    }
    const entry = INSTRUCTIONS.get(name);
    if (entry === undefined) {
        fail(context, `Unknown instruction "${name}"`, node);
    }
    if (entry.immediates === "block") {
        compileBlock(name, entry, node, context, out);
        return;
    }
    const [immediates, operandsAt] = readImmediates(name, entry, node.list, 1, context, node);
    for (const operand of node.list.slice(operandsAt)) {
        if (operand.list === undefined) {
            fail(context, `Unexpected "${operand.atom ?? operand.string}" after the immediates of "${name}"`, operand);
        }
        compileInstruction(operand, context, out);
    }
    out.push(...entry.code, ...immediates);
}
