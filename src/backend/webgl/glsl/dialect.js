// The two dialects of GLSL that the WebGL backends write shaders in: GLSL ES 3.00 ("webgl2") and
// GLSL ES 1.00 ("webgl"). A shader is written once, through a Glsl, whose methods give what
// differs. Indices are ints in GLSL ES 3.00; GLSL ES 1.00 has no integer arithmetic it promises,
// so there they are floats that hold integers, exact below 2^24, divided by idiv(), which
// corrects the rounding of a float quotient. Each value is a texel of a texture (see
// device/textures.js), which an input's function reads and decodes (texels.js) into the type its
// dtype is calculated in (dtypes.js), and each pixel of a draw computes one result element of each
// output.

import { sizeOf } from "../../../core/graph/shape.js";
import { log2, textureLayout } from "../device/textures.js";
import { layoutOf } from "../dtypes.js";
import { FUNCTIONS } from "./functions.js";
import { decodeTexel, decodeTexel4, encodeTexel, encodeTexel4, fetchTexel, outputTypeOf, samplerOf, zeroTexel } from "./texels.js";

// The inputs of a node as source() takes them: the number of values and the dtype of each.
export const inputsOf = (node) => node.inputs.map((input) => ({ "count": sizeOf(input.shape), "dtype": input.dtype }));

export class Glsl {
    // 2 or 1: the WebGL version, and so the dialect.
    version;
    // { version, texels, maxTextureSize, maxDrawBuffers }
    target;
    // The helper functions the shader uses (functions.js, or made by helper()): name -> source,
    // in the order first used.
    #functions = new Map();

    constructor(target) {
        this.target = target;
        this.version = target.version;
    }

    // The helper functions the shader has used so far, in order: for its first lines.
    get helpers() {
        return [...this.#functions.values()];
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

    // An index (an expression) as a float: float(x) in GLSL ES 3.00; in 1.00 it is one.
    real(index) {
        return this.version === 2 ? `float(${index})` : index;
    }

    // A float that holds a whole number (an expression) as an index: int(x) in GLSL ES 3.00.
    whole(float) {
        return this.version === 2 ? `int(${float})` : float;
    }

    // The pixel's column ("x") or row ("y") of the texture drawn, as an index.
    coordinate(axis) {
        return this.version === 2 ? `int(gl_FragCoord.${axis})` : `floor(gl_FragCoord.${axis})`;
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

    // Adds a helper function of functions.js to the shader, after those it needs.
    use(name) {
        for (const needed of FUNCTIONS[name].needs ?? []) {
            if (FUNCTIONS[needed][this.version] !== undefined) {
                this.use(needed);
            }
        }
        if (!this.#functions.has(name)) {
            this.#functions.set(name, FUNCTIONS[name][this.version]);
        }
        return name;
    }

    // Adds a helper function made for this shader (the rounding to a dtype, say) once, by name:
    // `source()` builds it the first time.
    helper(name, source) {
        if (!this.#functions.has(name)) {
            this.#functions.set(name, source());
        }
        return name;
    }

    // How this device holds a dtype (dtypes.js): { compute, kind, rounding }.
    layout(dtype) {
        const found = layoutOf(dtype, this.version);
        if (found === null) {
            throw new Error(`The WebGL device cannot hold dtype ${dtype}.`);
        }
        return found;
    }

    // The GLSL type a dtype is calculated in on this device: "float", "int" or "uint".
    computeOf(dtype) {
        return this.layout(dtype).compute;
    }

    // The dtype in which ops that only move values (transpose, slice, ...) read and write them,
    // whatever their own: on words, the words as they are.
    get moved() {
        return this.target.texels === "words" ? "uint32" : "float32";
    }

    // The declaration of input `j`, a texture of `count` values of a dtype, and of
    // `input{j}_at(index)`, which reads its element `index` as the type the dtype is calculated in;
    // or, `packed`, a texture of `count` texels of four float32 values, and `input{j}_at4(index)`,
    // which reads texel `index` as a vec4.
    input(j, { count, dtype, packed = false }) {
        const { width, height } = textureLayout(count, this.target.maxTextureSize);
        const name = `input${j}`;
        if (packed) {
            return [
                `uniform highp ${samplerOf(this.target.texels)} ${name};`,
                `vec4 ${name}_at4(${this.index} i) {`,
                `    return ${decodeTexel4(this, fetchTexel(this.version, name, width, height))};`,
                "}"
            ];
        }
        const type = this.computeOf(dtype);
        return [
            `uniform highp ${samplerOf(this.target.texels)} ${name};`,
            `${type} ${name}_at(${this.index} i) {`,
            `    return ${decodeTexel(this, fetchTexel(this.version, name, width, height), type)};`,
            "}"
        ];
    }

    /**
     * The lines of a fragment shader before main(): the version and the precisions (on GLSL ES
     * 1.00, the extension that several outputs need), the helper functions used so far, the
     * `declarations`, and on GLSL ES 3.00 the outputs, each as `outputs` declares it ("highp uvec4
     * result0"); GLSL ES 1.00 has gl_FragColor and gl_FragData. Called once the body is made,
     * which adds helpers.
     */
    prologue(declarations, outputs) {
        if (this.version === 2) {
            return [
                "#version 300 es",
                "precision highp float;",
                "precision highp int;",
                ...this.helpers,
                ...declarations,
                ...outputs.map((output, k) => `layout(location = ${k}) out ${output};`)
            ];
        }
        // WebGL 1 writes several outputs through WEBGL_draw_buffers.
        return [...(outputs.length > 1 ? ["#extension GL_EXT_draw_buffers : require"] : []), "precision highp float;", ...this.helpers, ...declarations];
    }

    // The line of main() that gives `i`, the index of the pixel's value, in a texture `width`
    // texels wide.
    pixelIndex(width) {
        return `    ${this.index} i = ${this.coordinate("y")} * ${this.literal(width)} + ${this.coordinate("x")};`;
    }

    // The first lines of main() in a texture laid out for `count` values: the index `i` of the
    // pixel's value, and the `early` statements, then the end, where the pixel holds none.
    valueIndex(count, early) {
        const { width } = textureLayout(count, this.target.maxTextureSize);
        return [this.pixelIndex(width), `    if (i >= ${this.literal(count)}) {`, ...early.map((line) => `        ${line}`), "        return;", "    }"];
    }

    // What output k of `outputs` is written to: result0, ... on GLSL ES 3.00.
    output(k = 0, outputs = 1) {
        if (this.version === 2) {
            return `result${k}`;
        }
        return outputs === 1 ? "gl_FragColor" : `gl_FragData[${k}]`;
    }

    /**
     * The source of a fragment shader that computes `count` result elements, one per pixel of
     * its output textures, each of `count` values.
     * - inputs:  { count, dtype } of each input texture (inputsOf()), or { count, packed: true }
     *            for one of four float32 values a texel (scratchLayout { packed: true })
     * - body:    lines that compute the results of element `i` (an index), which is below `count`
     * - results: { value, dtype } of each output: an expression in the type its dtype is
     *            calculated in, already rounded to the dtype; or { value, packed: true }, a vec4 of
     *            four float32 values for a packed texel; at most target.maxDrawBuffers of them
     */
    source({ inputs, count, body, results }) {
        // Written first: decoding and encoding texels can add helper functions.
        const declarations = inputs.flatMap((input, j) => this.input(j, input));
        const writes = results.map(({ value, dtype, packed }, k) => `    ${this.output(k, results.length)} = ${packed ? encodeTexel4(this, value) : encodeTexel(this, value, this.computeOf(dtype))};`);
        return [
            ...this.prologue(declarations, results.map((_, k) => `highp ${outputTypeOf(this.target.texels)} result${k}`)),
            "void main() {",
            ...this.valueIndex(count, results.map((_, k) => `${this.output(k, results.length)} = ${zeroTexel(this.target.texels)};`)),
            ...body.map((line) => `    ${line}`),
            ...writes,
            "}"
        ].join("\n");
    }
}
