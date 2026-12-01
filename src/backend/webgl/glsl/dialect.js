// The two dialects of GLSL that the WebGL backends write shaders in: GLSL ES 3.00 ("webgl2") and
// GLSL ES 1.00 ("webgl"). A shader is written once, through a Glsl, whose methods give what
// differs. Indices are ints in GLSL ES 3.00; GLSL ES 1.00 has no integer arithmetic it promises,
// so there they are floats that hold integers, exact below 2^24, divided by idiv(), which
// corrects the rounding of a float quotient. Each value is a texel of a texture (see
// textures.js), read by an input's function, and each pixel of a draw computes one result element.

import { textureLayout } from "../device/textures.js";
import { FUNCTIONS } from "./functions.js";

const log2 = (value) => Math.round(Math.log2(value));

export class Glsl {
    // 2 or 1: the WebGL version, and so the dialect.
    version;
    // { version, maxTextureSize, maxDrawBuffers }
    target;
    // The helper functions the shader uses, by name (functions.js), in the order first used.
    #functions = new Set();

    constructor(target) {
        this.target = target;
        this.version = target.version;
    }

    // The type of indices.
    get index() {
        return this.version === 2 ? "int" : "float";
    }

    // An index literal: 3 in GLSL ES 3.00, 3.0 in GLSL ES 1.00. Strings pass as they are.
    literal(value) {
        if (typeof value !== "number") {
            return value;
        }
        return this.version === 2 || !Number.isInteger(value) ? String(value) : `${value}.0`;
    }

    // Code in which the numbers interpolated are index literals: glsl.code`${a} * ${3}`.
    code(strings, ...values) {
        return strings.reduce((text, part, position) => text + this.literal(values[position - 1]) + part);
    }

    // The quotient of two non-negative indices, rounded down; `divisor` is a positive number.
    div(dividend, divisor) {
        if (divisor === 1) {
            return dividend;
        }
        if (this.version === 2) {
            return `((${dividend}) / ${divisor})`;
        }
        // A power of two divides a float exactly.
        if (2 ** log2(divisor) === divisor) {
            return `floor((${dividend}) / ${this.literal(divisor)})`;
        }
        this.use("idiv");
        return `idiv(${dividend}, ${this.literal(divisor)})`;
    }

    // The remainder of a non-negative index divided by a positive number.
    mod(dividend, divisor) {
        if (divisor === 1) {
            return this.literal(0);
        }
        if (this.version === 2) {
            return `((${dividend}) % ${divisor})`;
        }
        return `((${dividend}) - ${this.div(dividend, divisor)} * ${this.literal(divisor)})`;
    }

    // The head of a loop of `variable` from 0 to `count` (a number) - 1.
    loop(variable, count) {
        return this.version === 2
            ? `for (int ${variable} = 0; ${variable} < ${count}; ${variable}++)`
            : `for (float ${variable} = 0.0; ${variable} < ${this.literal(count)}; ${variable} += 1.0)`;
    }

    // Adds a helper function of functions.js to the shader.
    use(name) {
        for (const needed of FUNCTIONS[name].needs ?? []) {
            this.use(needed);
        }
        this.#functions.add(name);
        return name;
    }

    // The declaration of input `j`, a texture of `count` values, and of `input{j}_at(index)`,
    // which reads its element `index`.
    #input(j, count) {
        const { width, height } = textureLayout(count, this.target.maxTextureSize);
        const name = `input${j}`;
        if (this.version === 2) {
            const column = width === 1 ? "0" : `i & ${width - 1}`;
            const row = width === 1 ? "i" : `i >> ${log2(width)}`;
            return [
                `uniform highp sampler2D ${name};`,
                `float ${name}_at(int i) {`,
                `    return texelFetch(${name}, ivec2(${column}, ${row}), 0).r;`,
                "}"
            ];
        }
        return [
            `uniform highp sampler2D ${name};`,
            `float ${name}_at(float i) {`,
            `    float row = floor(i / ${this.literal(width)});`,
            `    return texture2D(${name}, vec2((i - row * ${this.literal(width)} + 0.5) / ${this.literal(width)}, (row + 0.5) / ${this.literal(height)})).r;`,
            "}"
        ];
    }

    /**
     * The source of a fragment shader that computes `count` result elements, one per pixel of
     * its output textures, each of `count` values.
     * - inputs:  the number of values of each input texture
     * - body:    lines that compute the results of element `i` (an index), which is below `count`
     * - results: an expression of each output (float), at most target.maxDrawBuffers of them
     */
    source({ inputs, count, body, results }) {
        const { width } = textureLayout(count, this.target.maxTextureSize);
        const declarations = inputs.flatMap((values, j) => this.#input(j, values));
        const helpers = [...this.#functions].map((name) => FUNCTIONS[name][this.version]);
        const indent = (lines) => lines.map((line) => `    ${line}`);
        if (this.version === 2) {
            return [
                "#version 300 es",
                "precision highp float;",
                "precision highp int;",
                ...declarations,
                ...results.map((_, k) => `layout(location = ${k}) out vec4 result${k};`),
                ...helpers,
                "void main() {",
                `    int i = int(gl_FragCoord.y) * ${width} + int(gl_FragCoord.x);`,
                `    if (i >= ${count}) {`,
                ...results.map((_, k) => `        result${k} = vec4(0.0);`),
                "        return;",
                "    }",
                ...indent(body),
                ...results.map((result, k) => `    result${k} = vec4(${result}, 0.0, 0.0, 0.0);`),
                "}"
            ].join("\n");
        }
        // WebGL 1 writes several outputs through WEBGL_draw_buffers.
        const output = (k) => (results.length === 1 ? "gl_FragColor" : `gl_FragData[${k}]`);
        return [
            ...(results.length > 1 ? ["#extension GL_EXT_draw_buffers : require"] : []),
            "precision highp float;",
            ...declarations,
            ...helpers,
            "void main() {",
            `    float i = floor(gl_FragCoord.y) * ${this.literal(width)} + floor(gl_FragCoord.x);`,
            `    if (i >= ${this.literal(count)}) {`,
            ...results.map((_, k) => `        ${output(k)} = vec4(0.0);`),
            "        return;",
            "    }",
            ...indent(body),
            ...results.map((result, k) => `    ${output(k)} = vec4(${result}, 0.0, 0.0, 0.0);`),
            "}"
        ].join("\n");
    }
}
