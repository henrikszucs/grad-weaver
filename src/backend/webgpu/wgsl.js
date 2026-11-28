// WGSL source for the "webgpu" backend: conversions between dtypes, rounding to narrow dtypes,
// index arithmetic, and the emitter that turns a fused group of element-wise instructions into
// one compute shader. Everything here only builds source text; index.js runs it.
//
// Results are not bit-for-bit those of the reference kernels, as on the "js" backend. WGSL
// calculates float32 in float32 (the reference uses doubles and rounds once), its exp, log and
// division are accurate to a few units in the last place, and sums are added in another order.
// Integer arithmetic wraps as on the host and is exact. Rounding to a narrow dtype follows the
// host's rules exactly; the value it rounds may differ as float32 results do. Tests compare
// with tolerances.

import { getDType, promote } from "../../core/dtype.js";
import { sameShape, sizeOf } from "../../core/graph/shape.js";
import { stridesOf } from "../../ops/reference/util.js";
import { bitsOf, layoutOf, supports } from "./dtypes.js";

const ZERO = { "f32": "0.0", "i32": "0i", "u32": "0u" };
const WORKGROUP = 256;

// An exact float32 constant.
const constant = (value) => `bitcast<f32>(0x${bitsOf(value).toString(16)}u)`;

// A WGSL function that rounds a float32 to a float format, as floatCodec() in core/packed.js
// does (or as Float16Array does, for float16): to the nearest value, halfway cases to the even
// mantissa, with the format's rules for NaN, infinity and numbers beyond its range.
function floatRounding(name, format) {
    const { mantissaBits, smallestPower, max } = format;
    // x * 2^exponent, exact. WGSL promises ldexp only for exponents from -126 to 128; formats
    // with float32's range (bfloat16) need more, so they scale in two steps.
    const wide = mantissaBits - smallestPower > 120;
    const scaled = (x, exponent) => (wide ? `ldexp(ldexp(${x}, (${exponent}) / 2), (${exponent}) - (${exponent}) / 2)` : `ldexp(${x}, ${exponent})`);
    const lines = [
        `fn ${name}(x: f32) -> f32 {`,
        "    let bits = bitcast<u32>(x);",
        "    let sign = bits & 0x80000000u;",
        "    var magnitude = bits & 0x7fffffffu;",
        // NaN stays NaN (the input's own: WGSL refuses a NaN constant), or becomes 0.
        "    if (magnitude > 0x7f800000u) {",
        `        return ${format.nan === "keep" ? "x" : "0.0"};`,
        "    }"
    ];
    if (format.overflow === "infinity") {
        lines.push(
            `    if (bitcast<f32>(magnitude) >= ${constant(format.threshold)}) {`,
            "        return bitcast<f32>(sign | 0x7f800000u);",
            "    }"
        );
    } else {
        if (format.infinity === "keep") {
            lines.push("    if (magnitude == 0x7f800000u) {", "        return x;", "    }");
        }
        // Beyond the largest value: saturate. The bits of non-negative floats are in order.
        lines.push(`    magnitude = min(magnitude, 0x${bitsOf(max).toString(16)}u);`);
    }
    lines.push(
        `    let power = max(i32(magnitude >> 23u) - 127, ${smallestPower});`,
        "    let magnitudeValue = bitcast<f32>(magnitude);",
        `    let units = round(${scaled("magnitudeValue", `${mantissaBits} - power`)});`,
        `    return bitcast<f32>(sign | bitcast<u32>(${scaled("units", `power - ${mantissaBits}`)}));`,
        "}"
    );
    return lines.join("\n");
}

// A WGSL function that rounds a float32 to the nearest level of a codebook, with thresholds
// taken from the host's quantizer (see codebookRounding() in dtypes.js).
function tableRounding(name, { levels, thresholds, nan, zero, negativeZero }) {
    const lines = [
        `var<private> ${name}Levels: array<f32, ${levels.length}> = array<f32, ${levels.length}>(${levels.map(constant).join(", ")});`
    ];
    if (thresholds.length > 0) {
        lines.push(`var<private> ${name}Thresholds: array<f32, ${thresholds.length}> = array<f32, ${thresholds.length}>(${thresholds.map(constant).join(", ")});`);
    }
    lines.push(
        `fn ${name}(x: f32) -> f32 {`,
        "    let bits = bitcast<u32>(x);",
        "    if ((bits & 0x7fffffffu) > 0x7f800000u) {",
        `        return ${constant(nan)};`,
        "    }",
        "    if ((bits & 0x7fffffffu) == 0u) {",
        `        return select(${constant(zero)}, ${constant(negativeZero)}, bits != 0u);`,
        "    }",
        "    var low = 0u;"
    );
    if (thresholds.length > 0) {
        // How many thresholds lie at or below x: that is the index of its level.
        lines.push(
            `    var high = ${thresholds.length}u;`,
            "    loop {",
            "        if (low >= high) {",
            "            break;",
            "        }",
            "        let middle = (low + high) / 2u;",
            `        if (${name}Thresholds[middle] <= x) {`,
            "            low = middle + 1u;",
            "        } else {",
            "            high = middle;",
            "        }",
            "    }"
        );
    }
    lines.push(`    return ${name}Levels[low];`, "}");
    return lines.join("\n");
}

// A float32 converted to a 32-bit integer as a typed array does it (ToUint32 in JavaScript):
// rounded toward zero and wrapped modulo 2^32, with NaN and infinities as 0. Below 2^31 WGSL
// converts exactly; beyond, the remainder modulo 2^32 is calculated exactly in float32 (each
// product is a power-of-two scaling, and the difference is exact by Sterbenz's lemma).
const WRAP_TO_U32 = [
    "fn wrapToU32(x: f32) -> u32 {",
    "    if ((bitcast<u32>(x) & 0x7fffffffu) >= 0x7f800000u) {",
    "        return 0u;",
    "    }",
    "    let t = trunc(x);",
    "    if (abs(t) < 2147483648.0) {",
    "        return bitcast<u32>(i32(t));",
    "    }",
    "    return u32(t - floor(t * 2.3283064365386963e-10) * 4294967296.0);",
    "}"
].join("\n");

// The larger of two floats as Math.max finds it: NaN if either is NaN, and +0 rather than -0
// (the AND of the bits of two zeros). NaN is tested on the bits, because WGSL may assume that
// there is none, and its own max() returns the other operand.
const MAX_F32 = [
    "fn maxF32(a: f32, b: f32) -> f32 {",
    "    let aBits = bitcast<u32>(a);",
    "    let bBits = bitcast<u32>(b);",
    "    if ((aBits & 0x7fffffffu) > 0x7f800000u) {",
    "        return a;",
    "    }",
    "    if ((bBits & 0x7fffffffu) > 0x7f800000u) {",
    "        return b;",
    "    }",
    "    if (a == b) {",
    "        return bitcast<f32>(aBits & bBits);",
    "    }",
    "    return select(a, b, b > a);",
    "}"
].join("\n");

// 1 / (1 + exp(-x)) as the decomposition of sigmoid writes it (ops/definitions/composite.js):
// with exp(-|x|), which is at most 1, so that neither branch overflows.
const SIGMOID_F32 = [
    "fn sigmoidF32(x: f32) -> f32 {",
    "    let small = exp(-abs(x));",
    "    let sum = small + 1.0;",
    "    return select(small / sum, 1.0 / sum, x > 0.0);",
    "}"
].join("\n");

// quantize's code from the quotient x / scale, as an f32 holding an integer: rounded half to even
// (WGSL's round), saturated; NaN gives 0 (tested on the bits, because WGSL may assume that there
// is no NaN).
const QUANTIZE_F32 = [
    "fn quantizeF32(quotient: f32, smallest: f32, largest: f32) -> f32 {",
    "    if ((bitcast<u32>(quotient) & 0x7fffffffu) > 0x7f800000u) {",
    "        return 0.0;",
    "    }",
    "    return clamp(round(quotient), smallest, largest);",
    "}"
].join("\n");

/**
 * Builds one compute shader for a device. It knows how the device holds each dtype (see
 * dtypes.js), declares the buffers, and collects the helper functions that rounding to narrow
 * dtypes needs. `target` is { f16, maxWorkgroups } of the device.
 */
export class Shader {
    #target;
    #helpers = new Map();
    #usesF16 = false;

    constructor(target) {
        this.#target = target;
    }

    get maxWorkgroups() {
        return this.#target.maxWorkgroups;
    }

    layout(dtype) {
        const found = layoutOf(dtype, this.#target);
        if (found === null) {
            throw new Error(`The GPU cannot hold dtype ${dtype}.`);
        }
        if (found.storage === "f16") {
            this.#usesF16 = true;
        }
        return found;
    }

    // The WGSL type a dtype is calculated in: f32, i32 or u32.
    computeOf(dtype) {
        return this.layout(dtype).compute;
    }

    // A buffer element of a dtype, as the type it is calculated in.
    load(expression, dtype) {
        return this.layout(dtype).storage === "f16" ? `f32(${expression})` : expression;
    }

    // A calculated value of a dtype (already rounded to it), as its buffer holds it.
    store(expression, dtype) {
        return this.layout(dtype).storage === "f16" ? `f16(${expression})` : expression;
    }

    buffers(inputs, outputs) {
        const lines = inputs.map((dtype, position) => `@group(0) @binding(${position}) var<storage, read> input${position}: array<${this.layout(dtype).storage}>;`);
        outputs.forEach((dtype, position) => lines.push(`@group(0) @binding(${inputs.length + position}) var<storage, read_write> output${position}: array<${this.layout(dtype).storage}>;`));
        return lines;
    }

    // Rounds a value calculated for a dtype to the values the dtype can hold. Native dtypes
    // need nothing; narrow integers wrap or saturate; narrow floats and codebooks round.
    round(expression, dtype) {
        const { rounding } = this.layout(dtype);
        if (rounding === null) {
            return expression;
        }
        switch (rounding.kind) {
            case "wrap":
                // WGSL wants parentheses where arithmetic meets shifts and bit operations.
                return rounding.signed
                    ? `(((${expression}) << ${32 - rounding.bits}u) >> ${32 - rounding.bits}u)`
                    : `((${expression}) & ${2 ** rounding.bits - 1}u)`;
            case "clamp":
                return `clamp(${expression}, ${rounding.min}i, ${rounding.max}i)`;
            default: {
                if (!this.#helpers.has(dtype)) {
                    const name = `round${this.#helpers.size}`;
                    this.#helper(dtype, name, rounding.kind === "float" ? floatRounding(name, rounding) : tableRounding(name, rounding));
                }
                return `${this.#helpers.get(dtype).name}(${expression})`;
            }
        }
    }

    // quantize's code of an f32 quotient, as an f32 (see QUANTIZE_F32).
    quantize(quotient, smallest, largest) {
        return `${this.#helper("quantizeF32", "quantizeF32", QUANTIZE_F32)}(${quotient}, ${smallest}.0, ${largest}.0)`;
    }

    // The sigmoid of an f32 value.
    sigmoid(expression) {
        return `${this.#helper("sigmoidF32", "sigmoidF32", SIGMOID_F32)}(${expression})`;
    }

    // The larger of two values of a compute type; for f32, as Math.max finds it.
    max(a, b, type) {
        return type === "f32" ? `${this.#helper("maxF32", "maxF32", MAX_F32)}(${a}, ${b})` : `max(${a}, ${b})`;
    }

    // Adds a helper function to the shader once.
    #helper(key, name, source) {
        if (!this.#helpers.has(key)) {
            this.#helpers.set(key, { name, source });
        }
        return this.#helpers.get(key).name;
    }

    /**
     * A value of dtype `from` (in the type it is calculated in) as another compute type, exactly
     * where that type holds it. `expression` must be an identifier or a read: it may be used
     * twice. Floats convert to integers as a typed array stores them: rounded toward zero and
     * wrapped, NaN and infinities as 0.
     */
    widen(expression, from, to) {
        const source = this.computeOf(from);
        if (source === to) {
            return expression;
        }
        switch (to) {
            case "f32":
                // WGSL may round an integer beyond 2^24 either way; the host rounds to nearest.
                // The two 16-bit halves convert exactly, and their sum is rounded once.
                return from === "bool"
                    ? `f32(${expression})`
                    : `(f32(${expression} >> 16u) * 65536.0 + f32(${expression} & 65535${source === "u32" ? "u" : "i"}))`;
            case "i32":
                return source === "u32"
                    ? `bitcast<i32>(${expression})`
                    : `bitcast<i32>(${this.#helper("wrapToU32", "wrapToU32", WRAP_TO_U32)}(${expression}))`;
            default:
                return source === "i32"
                    ? `bitcast<u32>(${expression})`
                    : `${this.#helper("wrapToU32", "wrapToU32", WRAP_TO_U32)}(${expression})`;
        }
    }

    /**
     * Converts a value of one dtype to another, as castValues() in core/dtype.js does: to bool,
     * anything but zero is true; to a native integer, truncated and wrapped; to a packed dtype,
     * rounded to its nearest value and saturated.
     */
    convert(expression, from, to) {
        if (to === "bool") {
            if (from === "bool") {
                return expression;
            }
            // NaN counts as true. Tested on the bits, because WGSL may assume that there is no NaN.
            return this.computeOf(from) === "f32"
                ? `select(0u, 1u, (bitcast<u32>(${expression}) & 0x7fffffffu) != 0u)`
                : `select(0u, 1u, ${expression} != ${ZERO[this.computeOf(from)]})`;
        }
        const target = this.layout(to);
        if (target.rounding?.kind === "clamp") {
            const { min, max } = target.rounding;
            const source = this.computeOf(from);
            if (source === "f32") {
                // Rounded half to even, then saturated; NaN becomes 0.
                return `select(clamp(i32(round(${expression})), ${min}i, ${max}i), 0i, (bitcast<u32>(${expression}) & 0x7fffffffu) > 0x7f800000u)`;
            }
            return `clamp(${source === "u32" ? `i32(min(${expression}, 2147483647u))` : expression}, ${min}i, ${max}i)`;
        }
        return this.round(this.widen(expression, from, target.compute), to);
    }

    // The whole source: what the shader enables, its helper functions, then `lines`.
    source(lines) {
        const head = this.#usesF16 ? ["enable f16;", ""] : [];
        const helpers = [...this.#helpers.values()].flatMap((helper) => [helper.source, ""]);
        return [...head, ...helpers, ...lines].join("\n");
    }
}

/**
 * The offset that element `index` of a tensor of shape `shape` reads, when moving one step
 * along dimension d moves `steps[d]` elements in the data that is read. This one expression
 * serves broadcasting, transposing and reducing; only the steps differ (as in offsetMap()).
 */
export function offsetExpression(index, shape, steps) {
    const strides = stridesOf(shape);
    const terms = [];
    shape.forEach((size, dimension) => {
        if (steps[dimension] === 0 || size === 1) {
            return;
        }
        let coordinate = strides[dimension] === 1 ? index : `(${index} / ${strides[dimension]}u)`;
        if (dimension > 0) {
            coordinate = `(${coordinate} % ${size}u)`;
        }
        terms.push(steps[dimension] === 1 ? coordinate : `${coordinate} * ${steps[dimension]}u`);
    });
    return terms.length === 0 ? "0u" : terms.join(" + ");
}

// The steps that broadcast a tensor of shape `shape` to `resultShape` (see offsetExpression()).
export function broadcastSteps(shape, resultShape) {
    const strides = stridesOf(shape);
    const lead = resultShape.length - shape.length;
    return resultShape.map((_, dimension) => (dimension < lead || shape[dimension - lead] === 1 ? 0 : strides[dimension - lead]));
}

/**
 * How to cover `count` invocations with workgroups of `size`: a grid that stays within the
 * device's limit per dimension, and the stride that turns a grid position into an index:
 * index = id.x + id.y * stride.
 */
export function gridFor(count, size, maxPerDimension) {
    const groups = Math.max(1, Math.ceil(count / size));
    const x = Math.min(groups, maxPerDimension);
    return { "workgroups": [x, Math.ceil(groups / x), 1], "stride": x * size };
}

// --- Element-wise emitter ---------------------------------------------------------------------

// a > b for operands of any dtypes, exact where the host's comparison is.
function compare(shader, a, b) {
    const left = shader.computeOf(a.dtype);
    const right = shader.computeOf(b.dtype);
    if (left === "f32" || right === "f32") {
        return `${shader.widen(a.name, a.dtype, "f32")} > ${shader.widen(b.name, b.dtype, "f32")}`;
    }
    if (left === right) {
        return `${a.name} > ${b.name}`;
    }
    // A signed and an unsigned integer: compared as numbers, not as bits.
    return left === "i32"
        ? `(${a.name} > 0i && bitcast<u32>(${a.name}) > ${b.name})`
        : `(${b.name} < 0i || ${a.name} > bitcast<u32>(${b.name}))`;
}

// The expression of each op, from its operands ({ name, dtype }: identifiers), the dtype of its
// result and the shader, in the type the result is calculated in, before it is rounded to the
// result's dtype. Operands are first converted to that type, as the host calculates on the
// numbers and stores the result in the result's dtype.
const EXPRESSION = {
    "add": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} + ${operand(shader, b, dtype)}`,
    "sub": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} - ${operand(shader, b, dtype)}`,
    // Integer products wrap in WGSL, as Math.imul does.
    "mul": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} * ${operand(shader, b, dtype)}`,
    "div": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} / ${operand(shader, b, dtype)}`,
    "greater": ([a, b], dtype, shader) => `select(0u, 1u, ${compare(shader, a, b)})`,
    "neg": ([a], dtype, shader) => {
        const type = shader.computeOf(dtype);
        return type === "f32" ? `-${operand(shader, a, dtype)}` : `(${ZERO[type]} - ${operand(shader, a, dtype)})`;
    },
    "abs": ([a], dtype, shader) => (shader.computeOf(dtype) === "u32" ? operand(shader, a, dtype) : `abs(${operand(shader, a, dtype)})`),
    // Written so that NaN stays NaN, as on the host.
    "relu": ([a], dtype, shader) => {
        const x = operand(shader, a, dtype);
        switch (shader.computeOf(dtype)) {
            case "f32":
                return `select(${x}, 0.0, ${x} < 0.0)`;
            case "i32":
                return `max(${x}, 0i)`;
            default:
                return x;
        }
    },
    "sqrt": ([a], dtype, shader) => `sqrt(${operand(shader, a, dtype)})`,
    "exp": ([a], dtype, shader) => `exp(${operand(shader, a, dtype)})`,
    "log": ([a], dtype, shader) => `log(${operand(shader, a, dtype)})`,
    "select": ([condition, a, b], dtype, shader) => `select(${operand(shader, b, dtype)}, ${operand(shader, a, dtype)}, ${condition.name} != 0u)`,
    // Rounds by itself (see Shader.convert()).
    "cast": ([a], dtype, shader) => shader.convert(a.name, a.dtype, dtype),
    // A composite op: calculated in f32 and rounded once, which is within the precision promised
    // on a GPU of its decomposition, which rounds each step.
    "sigmoid": ([a], dtype, shader) => shader.sigmoid(operand(shader, a, dtype)),
    // The quotient in f32, rounded as the host's kernel calculates it: in the array of the dtype
    // the operands promote to (float16 for two float16 operands, float32 for packed floats).
    // WGSL divides to within 2.5 units in the last place, so a quotient that close to a halfway
    // point can give the next code; with a power of two as the scale, the codes are the host's.
    "quantize": ([x, scale], dtype, shader) => {
        const { bits, signed } = getDType(dtype);
        const smallest = signed ? -(2 ** (bits - 1)) : 0;
        const largest = signed ? 2 ** (bits - 1) - 1 : 2 ** bits - 1;
        const calculated = getDType(promote(x.dtype, scale.dtype)).array === Float16Array ? "float16" : "float32";
        const quotient = shader.round(`(${shader.widen(x.name, x.dtype, "f32")} / ${shader.widen(scale.name, scale.dtype, "f32")})`, calculated);
        const type = shader.computeOf(dtype);
        const code = `${type}(${shader.quantize(quotient, smallest, largest)})`;
        // Where f32 cannot hold the largest code (int32, uint32), the bound is the next power of
        // two, which WGSL converts to the largest f32 below it: saturate in the integer instead.
        return Math.fround(largest) === largest
            ? code
            : `select(${code}, ${largest}${type === "i32" ? "i" : "u"}, ${shader.quantize(quotient, smallest, largest)} >= ${Math.fround(largest)}.0)`;
    }
};

// Composite ops whose expression holds only where every operand has the result's dtype.
const SAME_DTYPE = new Set(["sigmoid"]);

// Ops whose expression is already a value of the result's dtype.
const ROUNDED = new Set(["greater", "cast"]);

function operand(shader, { name, dtype }, resultDType) {
    return shader.widen(name, dtype, shader.computeOf(resultDType));
}

// True if the emitter has code for an instruction: a known op, on dtypes the device holds,
// whose result the GPU can calculate exactly (see supports() in dtypes.js).
export function canEmit(instruction, program) {
    const { values } = program;
    const dtype = values[instruction.output].dtype;
    return Object.hasOwn(EXPRESSION, instruction.op)
        && supports(instruction.op, dtype) !== null
        && instruction.inputs.every((input) => layoutOf(values[input].dtype) !== null)
        && (!SAME_DTYPE.has(instruction.op) || (getDType(dtype).kind === "float" && instruction.inputs.every((input) => values[input].dtype === dtype)));
}

/**
 * The compute shader of a fused group for concrete shapes.
 * - group:  a fused unit (see core/compiler/fusion.js)
 * - values: the program's values
 * - shapes: value index -> concrete shape
 * - target: { f16, maxWorkgroups } of the device
 * Returns { source, workgroups, count }. The shader binds the group's inputs, then its outputs.
 */
export function elementwiseShader(group, values, shapes, target) {
    const shader = new Shader(target);
    const resultShape = shapes[group.members[0].output];
    const count = sizeOf(resultShape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = shader.buffers(group.inputs.map((input) => values[input].dtype), group.outputs.map((output) => values[output].dtype));
    lines.push(
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }"
    );
    // Value index -> the operand that holds its element i.
    const operands = new Map();
    group.inputs.forEach((input, position) => {
        const shape = shapes[input];
        let index = offsetExpression("i", resultShape, broadcastSteps(shape, resultShape));
        if (sameShape(shape, resultShape)) {
            index = "i";
        } else if (sizeOf(shape) === 1) {
            index = "0u";
        }
        const dtype = values[input].dtype;
        lines.push(`    let r${position} = ${shader.load(`input${position}[${index}]`, dtype)};`);
        operands.set(input, { "name": `r${position}`, dtype });
    });
    group.members.forEach((member, position) => {
        const dtype = values[member.output].dtype;
        const expression = EXPRESSION[member.op](member.inputs.map((input) => operands.get(input)), dtype, shader);
        lines.push(`    let v${position} = ${ROUNDED.has(member.op) ? expression : shader.round(expression, dtype)};`);
        operands.set(member.output, { "name": `v${position}`, dtype });
    });
    group.outputs.forEach((output, position) => lines.push(`    output${position}[i] = ${shader.store(operands.get(output).name, values[output].dtype)};`));
    lines.push("}");
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}
