// The element-wise emitter of the WebGL backends: turns a fused group of element-wise instructions
// (see core/compiler/fusion.js) into fragment shaders, in either dialect (dialect.js). EXPRESSION
// holds the GLSL of each op, for every dtype the devices hold (values.js): an element-wise op
// needs an entry here, as in the WGSL emitter's table, to run on WebGL. Up to maxDrawBuffers
// outputs are drawn at once; a group with more is drawn again for the rest.

import { getDType, integerRange, promote } from "../../../core/dtype/index.js";
import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { layoutOf, supports } from "../dtypes.js";
import { Glsl } from "./dialect.js";
import { offset } from "./indexing.js";
import { exactFloat } from "./rounding.js";
import { boolOf, convert, isTrue, maxOf, minOf, round, widen } from "./values.js";

// a > b for operands of any dtypes, exact where the host's comparison is.
function compare(glsl, a, b) {
    const left = glsl.computeOf(a.dtype);
    const right = glsl.computeOf(b.dtype);
    if (left === "float" || right === "float") {
        return `${widen(glsl, a.name, a.dtype, "float")} > ${widen(glsl, b.name, b.dtype, "float")}`;
    }
    if (left === right) {
        return `${a.name} > ${b.name}`;
    }
    // A signed and an unsigned integer: compared as numbers, not as bits. The sign is read from
    // the bits as a uint: a driver that sees int(x) and x as one value can compare both unsigned
    // (ANGLE on Direct3D 11, AMD).
    return left === "int"
        ? `((uint(${a.name}) & 0x80000000u) == 0u && uint(${a.name}) > ${b.name})`
        : `((uint(${b.name}) & 0x80000000u) != 0u || ${a.name} > uint(${b.name}))`;
}

// a == b for operands of any dtypes, as numbers: false for NaN where the dialect sees the bits.
function equality(glsl, a, b) {
    const left = glsl.computeOf(a.dtype);
    const right = glsl.computeOf(b.dtype);
    if (left === "float" || right === "float") {
        const x = widen(glsl, a.name, a.dtype, "float");
        const y = widen(glsl, b.name, b.dtype, "float");
        return glsl.version === 2 ? `(${x} == ${y} && (floatBitsToUint(${x}) & 0x7fffffffu) <= 0x7f800000u)` : `${x} == ${y}`;
    }
    if (left === right) {
        return `${a.name} == ${b.name}`;
    }
    // A signed and an unsigned integer, the sign read from the bits as in compare().
    return left === "int"
        ? `((uint(${a.name}) & 0x80000000u) == 0u && uint(${a.name}) == ${b.name})`
        : `((uint(${b.name}) & 0x80000000u) == 0u && ${a.name} == uint(${b.name}))`;
}

// An operand ({ name, dtype }: an identifier) in the type the result is calculated in.
const operand = (glsl, { name, dtype }, result) => widen(glsl, name, dtype, glsl.computeOf(result));

// A call of a function of math.js on operands in the type the result is calculated in.
const math = (name) => (operands, dtype, glsl, ...rest) => `${glsl.use(name)}(${[...operands.map((x) => operand(glsl, x, dtype)), ...rest].join(", ")})`;

// A float function of one operand (floor, ...); an integer is its own result (on "webgl" a whole
// float, which the function keeps).
const onFloats = (name) => ([a], dtype, glsl) => (glsl.computeOf(dtype) === "float" ? `${typeof name === "function" ? name(glsl) : name}(${operand(glsl, a, dtype)})` : operand(glsl, a, dtype));

// The bits of a float operand, for the tests of NaN and infinities (GLSL ES 3.00 only).
const magnitude = (a) => `(floatBitsToUint(${a.name}) & 0x7fffffffu)`;

// The expression of each op, from its operands, the dtype of its result and the Glsl, in the type
// the result is calculated in, before it is rounded to the result's dtype. Operands are first
// converted to that type, as the host calculates on the numbers and stores the result in the
// result's dtype.
const EXPRESSION = {
    "add": ([a, b], dtype, glsl) => `${operand(glsl, a, dtype)} + ${operand(glsl, b, dtype)}`,
    "sub": ([a, b], dtype, glsl) => `${operand(glsl, a, dtype)} - ${operand(glsl, b, dtype)}`,
    // Integer products wrap in GLSL ES 3.00, as Math.imul does.
    "mul": ([a, b], dtype, glsl) => `${operand(glsl, a, dtype)} * ${operand(glsl, b, dtype)}`,
    "div": ([a, b], dtype, glsl) => `${operand(glsl, a, dtype)} / ${operand(glsl, b, dtype)}`,
    "greater": ([a, b], dtype, glsl) => boolOf(glsl, compare(glsl, a, b)),
    // As Math.max and Math.min, also for NaN and signed zeros where the dialect sees the bits.
    "maximum": ([a, b], dtype, glsl) => maxOf(glsl, operand(glsl, a, dtype), operand(glsl, b, dtype), dtype),
    "minimum": ([a, b], dtype, glsl) => minOf(glsl, operand(glsl, a, dtype), operand(glsl, b, dtype), dtype),
    "neg": ([a], dtype, glsl) => {
        const x = operand(glsl, a, dtype);
        return { "float": `-${x}`, "int": `(0 - ${x})`, "uint": `(0u - ${x})` }[glsl.computeOf(dtype)];
    },
    // Of the smallest int, its own negation, as the host's wraps.
    "abs": ([a], dtype, glsl) => {
        const x = operand(glsl, a, dtype);
        return { "float": `abs(${x})`, "int": `(${x} < 0 ? 0 - ${x} : ${x})`, "uint": x }[glsl.computeOf(dtype)];
    },
    // Written so that NaN stays NaN, as on the host.
    "relu": ([a], dtype, glsl) => {
        const x = operand(glsl, a, dtype);
        return { "float": `(${x} < 0.0 ? 0.0 : ${x})`, "int": `max(${x}, 0)`, "uint": x }[glsl.computeOf(dtype)];
    },
    "sqrt": ([a], dtype, glsl) => `sqrt(${operand(glsl, a, dtype)})`,
    "exp": ([a], dtype, glsl) => `exp(${operand(glsl, a, dtype)})`,
    "log": ([a], dtype, glsl) => `log(${operand(glsl, a, dtype)})`,
    // Not GLSL's tanh, which GLSL ES 1.00 lacks and some GPUs calculate through exp(), which
    // overflows (see functions.js).
    "tanh": ([a], dtype, glsl) => `${glsl.use("tanhF32")}(${operand(glsl, a, dtype)})`,
    // pow, sin, cos, erf, log1p, expm1 and the floored remainder as math.js calculates them.
    "pow": math("powF32"),
    "sin": (operands, dtype, glsl) => math("trigF32")(operands, dtype, glsl, "false"),
    "cos": (operands, dtype, glsl) => math("trigF32")(operands, dtype, glsl, "true"),
    "erf": math("erfF32"),
    "log1p": math("log1pF32"),
    "expm1": math("expm1F32"),
    // On "webgl" an integer dtype is held in floats: by 0, it gives 0, as on the host.
    "mod": ([a, b], dtype, glsl) => {
        const [x, y] = [operand(glsl, a, dtype), operand(glsl, b, dtype)];
        switch (glsl.computeOf(dtype)) {
            case "uint":
                return `(${x} % max(${y}, 1u))`;
            case "int":
                return `${glsl.use("modI32")}(${x}, ${y})`;
            default:
                return glsl.layout(dtype).kind === "float" ? `${glsl.use("modF32")}(${x}, ${y})` : `(${y} == 0.0 ? 0.0 : ${glsl.use("modF32")}(${x}, ${y}))`;
        }
    },
    "floor": onFloats("floor"),
    "ceil": onFloats("ceil"),
    // Halfway cases to the even integer, as on the host.
    "round": onFloats((glsl) => (glsl.version === 2 ? "roundEven" : glsl.use("roundEvenF"))),
    // As Math.sign: -0 stays -0 and NaN stays NaN, being neither above nor below 0.
    "sign": ([a], dtype, glsl) => {
        const x = operand(glsl, a, dtype);
        return { "float": `(${x} > 0.0 ? 1.0 : (${x} < 0.0 ? -1.0 : ${x}))`, "int": `sign(${x})`, "uint": `min(${x}, 1u)` }[glsl.computeOf(dtype)];
    },
    "equal": ([a, b], dtype, glsl) => boolOf(glsl, equality(glsl, a, b)),
    "logicalAnd": ([a, b], dtype, glsl) => boolOf(glsl, `${isTrue(glsl, a.name)} && ${isTrue(glsl, b.name)}`),
    "logicalOr": ([a, b], dtype, glsl) => boolOf(glsl, `${isTrue(glsl, a.name)} || ${isTrue(glsl, b.name)}`),
    "logicalNot": ([a], dtype, glsl) => boolOf(glsl, `!(${isTrue(glsl, a.name)})`),
    // On the bits, which "webgl" does not see (dtypes.js leaves them to the host there); an
    // integer is never NaN, and always finite.
    "isNaN": ([a], dtype, glsl) => boolOf(glsl, glsl.computeOf(a.dtype) === "float" ? `${magnitude(a)} > 0x7f800000u` : "false"),
    "isFinite": ([a], dtype, glsl) => boolOf(glsl, glsl.computeOf(a.dtype) === "float" ? `${magnitude(a)} < 0x7f800000u` : "true"),
    "select": ([condition, a, b], dtype, glsl) => `(${isTrue(glsl, condition.name)} ? ${operand(glsl, a, dtype)} : ${operand(glsl, b, dtype)})`,
    // Rounds by itself (see convert() in values.js).
    "cast": ([a], dtype, glsl) => convert(glsl, a.name, a.dtype, dtype),
    // A composite op: calculated in float and rounded once, which is within the precision
    // promised on a GPU of its decomposition, which rounds each step.
    "sigmoid": ([a], dtype, glsl) => `${glsl.use("sigmoidF32")}(${operand(glsl, a, dtype)})`,
    // The quotient in float, rounded as the host's kernel calculates it: in the array of the
    // dtype the operands promote to (float16 for two float16 operands, float32 for packed floats).
    "quantize": ([x, scale], dtype, glsl) => {
        const { smallest, largest } = integerRange(dtype);
        const calculated = getDType(promote(x.dtype, scale.dtype)).array === Float16Array ? "float16" : "float32";
        const quotient = round(glsl, `(${widen(glsl, x.name, x.dtype, "float")} / ${widen(glsl, scale.name, scale.dtype, "float")})`, calculated);
        const code = `${glsl.use("quantizeF32")}(${quotient}, ${exactFloat(smallest, glsl.version)}, ${exactFloat(largest, glsl.version)})`;
        const type = glsl.computeOf(dtype);
        if (type === "float") {
            return code;
        }
        // Where float cannot hold the largest code (int32, uint32), the bound is the next power of
        // two, which int() cannot convert: saturate in the integer instead.
        const converted = `${type}(${code})`;
        return Math.fround(largest) === largest ? converted : `(${code} >= ${Math.fround(largest)}.0 ? ${largest}${type === "uint" ? "u" : ""} : ${converted})`;
    }
};

// Composite ops whose expression holds only where every operand has the result's dtype.
const SAME_DTYPE = new Set(["sigmoid"]);

// Ops whose expression is already a value of the result's dtype.
const ROUNDED = new Set(["greater", "equal", "logicalAnd", "logicalOr", "logicalNot", "isNaN", "isFinite", "cast"]);

/** The element-wise ops the emitter has code for: each also gets a kernel of its own (kernels/). */
export function elementwiseOps() {
    return Object.keys(EXPRESSION);
}

// True if the emitter has code for an instruction on a WebGL version: a known op, on dtypes the
// device holds, whose result the GPU can calculate exactly (see supports() in dtypes.js).
export function canEmit(instruction, program, version) {
    const { values } = program;
    const dtype = values[instruction.output].dtype;
    return Object.hasOwn(EXPRESSION, instruction.op)
        && supports(instruction.op, dtype, version) !== null
        && instruction.inputs.every((input) => layoutOf(values[input].dtype, version) !== null)
        && (!SAME_DTYPE.has(instruction.op) || (getDType(dtype).kind === "float" && instruction.inputs.every((input) => values[input].dtype === dtype)));
}

/**
 * The fragment shaders of a fused group for concrete shapes, each drawing some of its outputs.
 * - group:  a fused unit (see core/compiler/fusion.js)
 * - values: the program's values
 * - shapes: value index -> concrete shape
 * - target: { version, texels, maxTextureSize, maxDrawBuffers } of the device
 * Returns [{ source, outputs }], `outputs` the positions in group.outputs that a shader draws, and
 * `count`, the elements of each output. Every shader reads the group's inputs, in order.
 */
export function elementwiseShaders(group, values, shapes, target) {
    const resultShape = shapes[group.members[0].output];
    const count = sizeOf(resultShape);
    const positions = group.outputs.map((_, position) => position);
    const chunks = [];
    for (let start = 0; start < positions.length; start += target.maxDrawBuffers) {
        chunks.push(positions.slice(start, start + target.maxDrawBuffers));
    }
    const shaders = chunks.map((outputs) => {
        const glsl = new Glsl(target);
        const body = [];
        // Value index -> the operand ({ name, dtype }) that holds its element i.
        const operands = new Map();
        group.inputs.forEach((input, position) => {
            const shape = shapes[input];
            let index = offset(glsl, "i", resultShape, broadcastSteps(shape, resultShape));
            if (sameShape(shape, resultShape)) {
                index = "i";
            } else if (sizeOf(shape) === 1) {
                index = glsl.literal(0);
            }
            const { dtype } = values[input];
            body.push(`${glsl.computeOf(dtype)} r${position} = input${position}_at(${index});`);
            operands.set(input, { "name": `r${position}`, dtype });
        });
        group.members.forEach((member, position) => {
            const { dtype } = values[member.output];
            const expression = EXPRESSION[member.op](member.inputs.map((input) => operands.get(input)), dtype, glsl);
            body.push(`${glsl.computeOf(dtype)} v${position} = ${ROUNDED.has(member.op) ? expression : round(glsl, expression, dtype)};`);
            operands.set(member.output, { "name": `v${position}`, dtype });
        });
        const inputs = group.inputs.map((input) => ({ "count": sizeOf(shapes[input]), "dtype": values[input].dtype }));
        const results = outputs.map((position) => ({ "value": operands.get(group.outputs[position]).name, "dtype": values[group.outputs[position]].dtype }));
        return { "source": glsl.source({ inputs, count, body, results }), outputs };
    });
    return { shaders, count };
}
