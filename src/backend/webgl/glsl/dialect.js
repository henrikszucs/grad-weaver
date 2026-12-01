// The two dialects of GLSL that the WebGL backends write shaders in: GLSL ES 3.00 ("webgl2") and
// GLSL ES 1.00 ("webgl"). A shader is written once, through a Glsl, whose methods give what
// differs. Indices are ints in GLSL ES 3.00; GLSL ES 1.00 has no integer arithmetic it promises,
// so there they are floats that hold integers, exact below 2^24, divided by idiv(), which
// corrects the rounding of a float quotient. Each value is a texel of a texture (see
// device/textures.js), which an input's function reads and decodes into the type its dtype is
// calculated in (dtypes.js), and each pixel of a draw computes one result element of each output.

import { sizeOf } from "../../../core/graph/shape.js";
import { textureLayout } from "../device/textures.js";
import { layoutOf } from "../dtypes.js";
import { FUNCTIONS } from "./functions.js";

const log2 = (value) => Math.round(Math.log2(value));

// The inputs of a node as source() takes them: the number of values and the dtype of each.
export const inputsOf = (node) => node.inputs.map((input) => ({ "count": sizeOf(input.shape), "dtype": input.dtype }));

export class Glsl {
    // 2 or 1: the WebGL version, and so the dialect.
    version;
    // { version, texels, maxTextureSize, maxDrawBuffers }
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

    // The GLSL type a dtype is calculated in on this device: "float", "int" or "uint".
    computeOf(dtype) {
        const layout = layoutOf(dtype, this.target.texels);
        if (layout === null) {
            throw new Error(`The WebGL device cannot hold dtype ${dtype}.`);
        }
        return layout.compute;
    }

    // The texel at index `i` of a texture of `width` x `height` texels, as its sampler gives it.
    #fetch(sampler, width, height) {
        if (this.version === 2) {
            const column = width === 1 ? "0" : `i & ${width - 1}`;
            const row = width === 1 ? "i" : `i >> ${log2(width)}`;
            return `texelFetch(${sampler}, ivec2(${column}, ${row}), 0)`;
        }
        return [
            `texture2D(${sampler}, vec2((i - floor(i / ${this.literal(width)}) * ${this.literal(width)} + 0.5) / ${this.literal(width)},`,
            ` (floor(i / ${this.literal(width)}) + 0.5) / ${this.literal(height)}))`
        ].join("");
    }

    // The value of a texel (an expression of it), as the type `type` it is calculated in.
    #decode(texel, type) {
        if (this.target.texels === "words") {
            return { "float": `uintBitsToFloat(${texel}.r)`, "int": `int(${texel}.r)`, "uint": `${texel}.r` }[type];
        }
        return `${texel}.r`;
    }

    // A value calculated as `type`, as a texel holds it.
    #encode(value, type) {
        if (this.target.texels === "words") {
            const word = { "float": `floatBitsToUint(${value})`, "int": `uint(${value})`, "uint": value }[type];
            return `uvec4(${word}, 0u, 0u, 0u)`;
        }
        return `vec4(${value}, 0.0, 0.0, 0.0)`;
    }

    // The sampler type of the textures.
    get #sampler() {
        return this.target.texels === "words" ? "usampler2D" : "sampler2D";
    }

    // A texel of zeros, written where a pixel holds no element.
    get #zero() {
        return this.target.texels === "words" ? "uvec4(0u)" : "vec4(0.0)";
    }

    // The declaration of input `j`, a texture of `count` values of a dtype, and of
    // `input{j}_at(index)`, which reads its element `index` as the type the dtype is calculated in.
    #input(j, { count, dtype }) {
        const { width, height } = textureLayout(count, this.target.maxTextureSize);
        const name = `input${j}`;
        const type = this.computeOf(dtype);
        return [
            `uniform highp ${this.#sampler} ${name};`,
            `${type} ${name}_at(${this.index} i) {`,
            `    return ${this.#decode(this.#fetch(name, width, height), type)};`,
            "}"
        ];
    }

    // The head of a fragment shader of `outputs` outputs that computes `count` result elements,
    // each in a pixel, up to `{`: the index `i` of the pixel's element, then `early` (lines that
    // set each output) where the pixel holds none.
    #head(count, outputs, declarations, early) {
        const { width } = textureLayout(count, this.target.maxTextureSize);
        const helpers = [...this.#functions].map((name) => FUNCTIONS[name][this.version]);
        const main = [
            "void main() {",
            this.version === 2
                ? `    int i = int(gl_FragCoord.y) * ${width} + int(gl_FragCoord.x);`
                : `    float i = floor(gl_FragCoord.y) * ${this.literal(width)} + floor(gl_FragCoord.x);`,
            `    if (i >= ${this.literal(count)}) {`,
            ...early.map((line) => `        ${line}`),
            "        return;",
            "    }"
        ];
        if (this.version === 2) {
            const type = this.target.texels === "words" ? "uvec4" : "vec4";
            return [
                "#version 300 es",
                "precision highp float;",
                "precision highp int;",
                ...declarations,
                ...Array.from({ "length": outputs }, (_, k) => `layout(location = ${k}) out highp ${type} result${k};`),
                ...helpers,
                ...main
            ];
        }
        // WebGL 1 writes several outputs through WEBGL_draw_buffers.
        return [
            ...(outputs > 1 ? ["#extension GL_EXT_draw_buffers : require"] : []),
            "precision highp float;",
            ...declarations,
            ...helpers,
            ...main
        ];
    }

    // What output k of `outputs` is written to.
    #output(k, outputs) {
        if (this.version === 2) {
            return `result${k}`;
        }
        return outputs === 1 ? "gl_FragColor" : `gl_FragData[${k}]`;
    }

    /**
     * The source of a fragment shader that computes `count` result elements, one per pixel of
     * its output textures, each of `count` values.
     * - inputs:  { count, dtype } of each input texture (inputsOf())
     * - body:    lines that compute the results of element `i` (an index), which is below `count`
     * - results: { value, dtype } of each output: an expression in the type its dtype is
     *            calculated in, already rounded to the dtype; at most target.maxDrawBuffers of them
     */
    source({ inputs, count, body, results }) {
        const declarations = inputs.flatMap((input, j) => this.#input(j, input));
        return [
            ...this.#head(count, results.length, declarations, results.map((_, k) => `${this.#output(k, results.length)} = ${this.#zero};`)),
            ...body.map((line) => `    ${line}`),
            ...results.map(({ value, dtype }, k) => `    ${this.#output(k, results.length)} = ${this.#encode(value, this.computeOf(dtype))};`),
            "}"
        ].join("\n");
    }

    // The source of a fragment shader that copies the first `count` texels of a texture of
    // `width` texels a row into one laid out for `count` values, as they are.
    copy(count, width) {
        const height = Math.ceil(count / width);
        const declarations = [`uniform highp ${this.#sampler} input0;`];
        return [
            ...this.#head(count, 1, declarations, [`${this.#output(0, 1)} = ${this.#zero};`]),
            `    ${this.#output(0, 1)} = ${this.#fetch("input0", width, height)};`,
            "}"
        ].join("\n");
    }
}
