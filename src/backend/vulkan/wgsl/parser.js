// The parser of the WGSL that the GPU backends write: a module's declarations and their
// statements, as trees (statements: statement-parser.js; expressions and types: expressions.js).
//
// Declarations: { kind: "fn", name, params: [{ name, type, attributes }], returns, body,
// attributes }, { kind: "var", space, access, name, type, init, attributes } (module scope),
// { kind: "const", name, type, init }; `enable` and `requires` are read and left out.
// Statements: "let", "var", "const" ({ name, type, init }), "assign" ({ target, op, value }: op
// "=" or a compound one, "+=" for ++), "phony" ({ value }: _ = value), "call" ({ call }), "if"
// ({ condition, then, otherwise }), "for" ({ init, condition, update, body }), "while"
// ({ condition, body }), "loop" ({ body, continuing, breakIf }), "switch" ({ selector, clauses:
// [{ selectors, body }]: a selector null is default), "break", "continue", "return" ({ value }),
// and "block" ({ body }). A body is a list of statements.

import { parseExpression, parseType, Reader } from "./expressions.js";
import { tokenize } from "./lexer.js";
import { parseBinding, parseBody, parseSpace } from "./statement-parser.js";

/** The declarations of a source. */
export function parse(source) {
    const reader = new Reader(tokenize(source));
    const declarations = [];
    while (reader.token.kind !== "eof") {
        if (reader.take("enable") || reader.take("requires")) {
            while (!reader.take(";")) {
                reader.next();
            }
            continue;
        }
        const attributes = parseAttributes(reader);
        const line = reader.line;
        if (reader.take("fn")) {
            declarations.push({ "kind": "fn", ...parseFunction(reader), attributes, line });
        } else if (reader.take("var")) {
            const { space, access } = parseSpace(reader);
            const { name, type, init } = parseBinding(reader);
            declarations.push({ "kind": "var", space, access, name, type, init, attributes, line });
        } else if (reader.take("const")) {
            declarations.push({ "kind": "const", ...parseBinding(reader), line });
        } else {
            throw reader.error(`Expected a declaration, found "${reader.token.text ?? reader.token.value}"`);
        }
    }
    return declarations;
}

// Attributes before a declaration or parameter: { name: [arguments] }.
function parseAttributes(reader) {
    const attributes = {};
    while (reader.take("@")) {
        const name = reader.name();
        const args = [];
        if (reader.take("(")) {
            while (!reader.take(")")) {
                args.push(reader.token.kind === "identifier" ? { "kind": "identifier", "name": reader.name(), "line": reader.line } : parseExpression(reader));
                if (!reader.is(")")) {
                    reader.expect(",");
                }
            }
        }
        attributes[name] = args;
    }
    return attributes;
}

function parseFunction(reader) {
    const name = reader.name();
    reader.expect("(");
    const params = [];
    while (!reader.take(")")) {
        const attributes = parseAttributes(reader);
        const param = reader.name();
        reader.expect(":");
        params.push({ "name": param, "type": parseType(reader), attributes });
        if (!reader.is(")")) {
            reader.expect(",");
        }
    }
    let returns = null;
    if (reader.take("->")) {
        parseAttributes(reader);
        returns = parseType(reader);
    }
    return { name, params, returns, "body": parseBody(reader) };
}
