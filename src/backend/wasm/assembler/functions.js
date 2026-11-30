// Reads a function's header and assembles its body. The header is, in this order:
// "$name?", "(export "name")*", "(param ...)*", "(result T)?", "(local ...)*". A param or a local
// is either named, one per paren, "(param $x i32)", or unnamed, several per paren,
// "(param i32 f64)". A function has at most one result.

import { VALUE_TYPES, unsigned, vector } from "./encode.js";
import { compileInstruction, fail } from "./instructions.js";
import { END } from "./opcodes.js";
import { functionLabel } from "./parse.js";

// The order the parts of a header come in.
const HEADER = ["export", "param", "result", "local"];

// The value type bytes of the atoms of a list from `at` on.
function typesOf(items, at, context) {
    return items.slice(at).map((item) => VALUE_TYPES.get(item.atom) ?? fail(context, `Unknown value type "${item.atom ?? item.string ?? "(...)"}"`, item));
}

// A function's header: { name, label, exports, params, results, locals, names, body } where
// params, results and locals are value type bytes, and names maps $names to local indices.
export function readFunction(node, index) {
    const items = node.list;
    const header = {
        "name": items[1]?.atom?.startsWith("$") ? items[1].atom : null,
        "label": functionLabel(items, index),
        "exports": [],
        "params": [],
        "results": [],
        "locals": [],
        "names": new Map()
    };
    const context = { "label": header.label };
    let at = header.name === null ? 1 : 2;
    let part = 0;
    for (; at < items.length; at += 1) {
        const item = items[at];
        const kind = item.list?.[0]?.atom;
        const rank = HEADER.indexOf(kind);
        if (rank === -1) {
            break;
        }
        if (rank < part) {
            fail(context, `"(${kind} ...)" after "(${HEADER[part]} ...)"`, item);
        }
        part = rank;
        if (kind === "export") {
            if (item.list.length !== 2 || item.list[1].string === undefined) {
                fail(context, "Expected \"(export \"name\")\"", item);
            }
            header.exports.push(item.list[1].string);
        } else if (kind === "result") {
            header.results.push(...typesOf(item.list, 1, context));
            if (header.results.length > 1) {
                fail(context, "A function may have at most one result", item);
            }
        } else {
            const into = kind === "param" ? header.params : header.locals;
            const named = item.list[1]?.atom?.startsWith("$") ? item.list[1].atom : null;
            if (named !== null) {
                if (item.list.length !== 3) {
                    fail(context, `Expected one type after "${named}"`, item);
                }
                if (header.names.has(named)) {
                    fail(context, `Duplicate local "${named}"`, item);
                }
                header.names.set(named, header.params.length + header.locals.length);
            }
            into.push(...typesOf(item.list, named === null ? 1 : 2, context));
        }
    }
    header.body = items.slice(at);
    return header;
}

// The locals of a function as the binary format declares them: runs of one type, each as its
// length and its type.
function localRuns(types) {
    const runs = [];
    for (const type of types) {
        if (runs.length > 0 && runs.at(-1)[1] === type) {
            runs.at(-1)[0] += 1;
        } else {
            runs.push([1, type]);
        }
    }
    return runs.map(([count, type]) => [...unsigned(count), type]);
}

// A function's entry in the code section: its size, its locals, its instructions, then "end".
// `functions` maps the module's function $names to their indices.
export function assembleFunction(header, functions, functionCount) {
    const context = {
        "label": header.label,
        "locals": header.names,
        "localCount": header.params.length + header.locals.length,
        functions,
        functionCount,
        "labels": []
    };
    const code = [];
    header.body.forEach((node) => compileInstruction(node, context, code));
    const body = [...vector(localRuns(header.locals)), ...code, END];
    return [...unsigned(body.length), ...body];
}
