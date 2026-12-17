// The parser of WGSL's expressions and types (the statements' parser, parser.js, builds on it):
// a reader over the lexer's tokens, and expressions by C's precedence, which agrees with WGSL's
// on every expression WGSL accepts. A `<` after a name that takes a template (vec2, array,
// bitcast, ...) opens its template list; elsewhere it compares.
//
// The trees: expressions are { kind, line, ... } of kinds "literal" ({ value, type }),
// "identifier" ({ name }), "unary" ({ op, operand }), "binary" ({ op, left, right }), "call"
// ({ name, template, args }: functions, built-ins and type constructors alike), "index"
// ({ base, index }) and "member" ({ base, name }); types are { name, template }, where template
// holds types and expressions (an array's length).

import { WgslError } from "./lexer.js";

// The names whose `<` opens a template list.
const TEMPLATED = new Set(["vec2", "vec3", "vec4", "array", "bitcast", "atomic", "ptr", "mat2x2", "mat3x3", "mat4x4",
    "subgroup_matrix_left", "subgroup_matrix_right", "subgroup_matrix_result", "subgroupMatrixLoad", "subgroupMatrixMultiply", "subgroupMatrixConvert"]);

// Binary operators by precedence, loosest first.
const LEVELS = [["||"], ["&&"], ["|"], ["^"], ["&"], ["==", "!="], ["<", "<=", ">", ">="], ["<<", ">>"], ["+", "-"], ["*", "/", "%"]];

// A reader of tokens: what the parsers of expressions and statements share.
export class Reader {
    #tokens;
    #at = 0;

    constructor(tokens) {
        this.#tokens = tokens;
    }

    get token() {
        return this.#tokens[this.#at];
    }

    get line() {
        return this.token.line;
    }

    // The token after the current one.
    peek(ahead = 1) {
        return this.#tokens[Math.min(this.#at + ahead, this.#tokens.length - 1)];
    }

    // True if the current token is this punctuation or keyword.
    is(text) {
        return (this.token.kind === "punctuation" || this.token.kind === "identifier") && this.token.text === text;
    }

    // Takes the current token if it is `text`: true if it did.
    take(text) {
        if (this.is(text)) {
            this.#at++;
            return true;
        }
        // A ">>" that closes two template lists is taken a ">" at a time.
        if (text === ">" && this.is(">>")) {
            this.#tokens[this.#at] = { ...this.token, "text": ">" };
            return true;
        }
        return false;
    }

    expect(text) {
        if (!this.take(text)) {
            throw this.error(`Expected "${text}", found "${this.token.text ?? this.token.value}"`);
        }
    }

    name() {
        if (this.token.kind !== "identifier") {
            throw this.error(`Expected a name, found "${this.token.text ?? this.token.value}"`);
        }
        return this.#tokens[this.#at++].text;
    }

    next() {
        return this.#tokens[this.#at++];
    }

    error(message) {
        return new WgslError(`${message}.`, this.line);
    }
}

/** A type: { name, template } (template null, or a list of types and expressions). */
export function parseType(reader) {
    const line = reader.line;
    const name = reader.name();
    return { name, "template": TEMPLATED.has(name) && reader.is("<") ? parseTemplate(reader) : null, line };
}

// The precedence level of + and -: an expression in a template list stops before comparisons and
// shifts, whose > and >> close template lists there.
const ADDITIVE = LEVELS.findIndex((level) => level.includes("+"));

// A template list: types, or expressions (array lengths). A lone name is read as a type, which
// resolves to a constant where it names one.
function parseTemplate(reader) {
    reader.expect("<");
    const items = [];
    while (!reader.take(">")) {
        const isType = reader.token.kind === "identifier" && [">", ">>", ",", "<"].includes(reader.peek().text);
        items.push(isType ? parseType(reader) : parseExpression(reader, ADDITIVE));
        if (!reader.is(">") && !reader.is(">>")) {
            reader.expect(",");
        }
    }
    return items;
}

/** An expression; with `level`, only operators of that precedence and tighter (LEVELS). */
export function parseExpression(reader, level = 0) {
    if (level === LEVELS.length) {
        return parseUnary(reader);
    }
    let left = parseExpression(reader, level + 1);
    for (;;) {
        const op = LEVELS[level].find((text) => reader.is(text));
        if (op === undefined) {
            return left;
        }
        const line = reader.line;
        reader.next();
        left = { "kind": "binary", op, left, "right": parseExpression(reader, level + 1), line };
    }
}

function parseUnary(reader) {
    const line = reader.line;
    for (const op of ["-", "!", "~", "&", "*"]) {
        if (reader.take(op)) {
            return { "kind": "unary", op, "operand": parseUnary(reader), line };
        }
    }
    return parsePostfix(reader, parsePrimary(reader));
}

function parsePostfix(reader, base) {
    for (;;) {
        const line = reader.line;
        if (reader.take("[")) {
            const index = parseExpression(reader);
            reader.expect("]");
            base = { "kind": "index", base, index, line };
        } else if (reader.take(".")) {
            base = { "kind": "member", base, "name": reader.name(), line };
        } else {
            return base;
        }
    }
}

function parsePrimary(reader) {
    const token = reader.token;
    const line = token.line;
    if (token.kind === "number") {
        reader.next();
        return { "kind": "literal", "value": token.value, "type": token.type, line };
    }
    if (reader.take("(")) {
        const inner = parseExpression(reader);
        reader.expect(")");
        return inner;
    }
    if (token.kind !== "identifier") {
        throw reader.error(`Expected an expression, found "${token.text}"`);
    }
    if (token.text === "true" || token.text === "false") {
        reader.next();
        return { "kind": "literal", "value": token.text === "true", "type": "bool", line };
    }
    const { name, template } = parseType(reader);
    if (reader.take("(")) {
        const args = [];
        while (!reader.take(")")) {
            args.push(parseExpression(reader));
            if (!reader.is(")")) {
                reader.expect(",");
            }
        }
        return { "kind": "call", name, template, args, line };
    }
    if (template !== null) {
        throw reader.error(`"${name}<...>" must be called`);
    }
    return { "kind": "identifier", name, line };
}
