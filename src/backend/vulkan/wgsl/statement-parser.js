// The parser of the WGSL statements that the GPU backends write (the declarations' parser,
// parser.js, builds on it): a body's statements as trees, of the kinds that parser.js lists.

import { parseExpression, parseType } from "./expressions.js";

const COMPOUND = ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="];

// var's address space and access mode: <storage, read>; none for a function's variable.
export function parseSpace(reader) {
    if (!reader.take("<")) {
        return { "space": "function", "access": null };
    }
    const space = reader.name();
    const access = reader.take(",") ? reader.name() : null;
    reader.expect(">");
    return { space, access };
}

// name, then ": type" and "= init", each optional, then ";".
export function parseBinding(reader) {
    const name = reader.name();
    const type = reader.take(":") ? parseType(reader) : null;
    const init = reader.take("=") ? parseExpression(reader) : null;
    reader.expect(";");
    return { name, type, init };
}

// { statements }
export function parseBody(reader) {
    reader.expect("{");
    const body = [];
    while (!reader.take("}")) {
        body.push(parseStatement(reader));
    }
    return body;
}

function parseStatement(reader) {
    const line = reader.line;
    const statement = parseStatementKind(reader);
    return { ...statement, line };
}

function parseStatementKind(reader) {
    if (reader.is("{")) {
        return { "kind": "block", "body": parseBody(reader) };
    }
    const declaration = parseDeclaration(reader);
    if (declaration !== null) {
        return declaration;
    }
    if (reader.take("if")) {
        return parseIf(reader);
    }
    if (reader.take("for")) {
        reader.expect("(");
        const line = reader.line;
        const init = reader.take(";") ? null : (parseDeclaration(reader) ?? parseSimple(reader, ";"));
        const condition = reader.is(";") ? null : parseExpression(reader);
        reader.expect(";");
        const update = reader.take(")") ? null : parseSimple(reader, ")");
        return { "kind": "for", "init": init === null ? null : { line, ...init }, condition, update, "body": parseBody(reader) };
    }
    if (reader.take("while")) {
        return { "kind": "while", "condition": parseExpression(reader), "body": parseBody(reader) };
    }
    if (reader.take("loop")) {
        return parseLoop(reader);
    }
    if (reader.take("switch")) {
        return parseSwitch(reader);
    }
    if (reader.take("break")) {
        reader.expect(";");
        return { "kind": "break" };
    }
    if (reader.take("continue")) {
        reader.expect(";");
        return { "kind": "continue" };
    }
    if (reader.take("return")) {
        const value = reader.is(";") ? null : parseExpression(reader);
        reader.expect(";");
        return { "kind": "return", value };
    }
    return parseSimple(reader, ";");
}

// A let, var or const of a function, with its ";"; null where the statement is none.
function parseDeclaration(reader) {
    const kind = ["let", "var", "const"].find((text) => reader.is(text));
    if (kind === undefined) {
        return null;
    }
    reader.next();
    if (kind === "var") {
        parseSpace(reader);
    }
    return { kind, ...parseBinding(reader) };
}

// An assignment, an increment or decrement, a call, or "_ = value", ended by `end`.
function parseSimple(reader, end) {
    const line = reader.line;
    if (reader.take("_")) {
        reader.expect("=");
        const value = parseExpression(reader);
        reader.expect(end);
        return { "kind": "phony", value, line };
    }
    const target = parseExpression(reader);
    let statement;
    if (reader.take("=")) {
        statement = { "kind": "assign", target, "op": "=", "value": parseExpression(reader) };
    } else if (reader.is("++") || reader.is("--")) {
        const op = reader.next().text === "++" ? "+=" : "-=";
        statement = { "kind": "assign", target, op, "value": { "kind": "literal", "value": 1n, "type": "abstract-int", line } };
    } else {
        const op = COMPOUND.find((text) => reader.is(text));
        if (op !== undefined) {
            reader.next();
            statement = { "kind": "assign", target, op, "value": parseExpression(reader) };
        } else if (target.kind === "call") {
            statement = { "kind": "call", "call": target };
        } else {
            throw reader.error("Expected an assignment or a call");
        }
    }
    reader.expect(end);
    return { ...statement, line };
}

function parseIf(reader) {
    const condition = parseExpression(reader);
    const then = parseBody(reader);
    let otherwise = null;
    if (reader.take("else")) {
        const line = reader.line;
        otherwise = reader.take("if") ? [{ ...parseIf(reader), line }] : parseBody(reader);
    }
    return { "kind": "if", condition, then, otherwise };
}

// loop { body continuing { ... break if condition; } }
function parseLoop(reader) {
    reader.expect("{");
    const body = [];
    let continuing = null;
    let breakIf = null;
    while (!reader.take("}")) {
        if (reader.take("continuing")) {
            reader.expect("{");
            continuing = [];
            while (!reader.take("}")) {
                if (reader.is("break") && reader.peek().text === "if") {
                    reader.next();
                    reader.next();
                    breakIf = parseExpression(reader);
                    reader.expect(";");
                } else {
                    continuing.push(parseStatement(reader));
                }
            }
        } else {
            body.push(parseStatement(reader));
        }
    }
    return { "kind": "loop", body, continuing, breakIf };
}

// switch selector { case a, b: { ... } default: { ... } }
function parseSwitch(reader) {
    const selector = parseExpression(reader);
    reader.expect("{");
    const clauses = [];
    while (!reader.take("}")) {
        const selectors = [];
        if (reader.take("default")) {
            selectors.push(null);
        } else {
            reader.expect("case");
            do {
                selectors.push(reader.take("default") ? null : parseExpression(reader));
            } while (reader.take(",") && !reader.is(":") && !reader.is("{"));
        }
        reader.take(":");
        clauses.push({ selectors, "body": parseBody(reader) });
    }
    return { "kind": "switch", selector, clauses };
}
