// Reads WebAssembly text into a tree of S-expressions. A node is a list, { "list": [...nodes] },
// or an atom, { "atom": "text" } (a keyword, a $name, a number) or { "string": "text" }; each
// has the line and column where it starts. Comments are ";;" to the end of the line and "(;"
// to ";)". Strings take the escapes \" \\ \n and \t.

// How error messages name a function, given its list and its index: by its $name, its export,
// or its index.
export function functionLabel(list, index) {
    const named = list[1];
    if (named?.atom?.startsWith("$")) {
        return named.atom;
    }
    const exported = list.find((node) => node.list?.[0]?.atom === "export" && node.list[1]?.string !== undefined);
    return exported === undefined ? `${index}` : `"${exported.list[1].string}"`;
}

// Where a node starts, as error messages give it.
export function position(node) {
    return `line ${node.line}, column ${node.column}`;
}

const ESCAPES = { "\"": "\"", "\\": "\\", "n": "\n", "t": "\t" };

export function parse(text) {
    const top = [];
    const open = [];
    let line = 1;
    let lineStart = 0;
    let index = 0;
    const here = () => ({ "line": line, "column": index - lineStart + 1 });
    const fail = (message, at = here()) => {
        throw new Error(`${message} at line ${at.line}, column ${at.column}`);
    };
    const add = (node) => (open.length === 0 ? top : open.at(-1).list).push(node);
    while (index < text.length) {
        const character = text[index];
        if (character === "\n") {
            line += 1;
            lineStart = index + 1;
            index += 1;
        } else if (/\s/.test(character)) {
            index += 1;
        } else if (text.startsWith(";;", index)) {
            index = text.indexOf("\n", index);
            index = index === -1 ? text.length : index;
        } else if (text.startsWith("(;", index)) {
            const at = here();
            const end = text.indexOf(";)", index + 2);
            if (end === -1) {
                fail("Unclosed block comment", at);
            }
            for (; index < end + 2; index += 1) {
                if (text[index] === "\n") {
                    line += 1;
                    lineStart = index + 1;
                }
            }
        } else if (character === "(") {
            const node = { "list": [], ...here() };
            add(node);
            open.push(node);
            index += 1;
        } else if (character === ")") {
            if (open.length === 0) {
                fail("Unexpected \")\"");
            }
            open.pop();
            index += 1;
        } else if (character === "\"") {
            const at = here();
            let value = "";
            index += 1;
            while (text[index] !== "\"") {
                if (index >= text.length || text[index] === "\n") {
                    fail("Unclosed string", at);
                }
                if (text[index] === "\\") {
                    const escape = text[index + 1];
                    if (ESCAPES[escape] === undefined) {
                        fail(`Unknown escape "\\${escape}" in a string`);
                    }
                    value += ESCAPES[escape];
                    index += 2;
                } else {
                    value += text[index];
                    index += 1;
                }
            }
            index += 1;
            add({ "string": value, ...at });
        } else {
            const at = here();
            const end = text.slice(index).search(/[\s()";]/);
            const atom = end === -1 ? text.slice(index) : text.slice(index, index + end);
            index += atom.length;
            add({ "atom": atom, ...at });
        }
    }
    if (open.length > 0) {
        const innermost = open.at(-1);
        const head = innermost.list[0]?.atom;
        const inFunction = open.find((node) => node.list[0]?.atom === "func");
        const functions = open[0].list.filter((node) => node.list?.[0]?.atom === "func");
        const what = head === undefined ? "\"(\"" : `"(" of "${head}"`;
        const where = inFunction === undefined ? "" : ` in function ${functionLabel(inFunction.list, functions.indexOf(inFunction))}`;
        fail(`Unclosed ${what}${where}`, innermost);
    }
    return top;
}
