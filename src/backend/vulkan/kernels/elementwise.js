// The element-wise emitter of the "vulkan" backend: a fused group of element-wise instructions
// (core/compiler/fusion.js) as one compute shader, in the WGSL that the backend's compiler takes
// (../wgsl/). EXPRESSION holds each op's expression, as the "webgpu" backend's does
// (../../webgpu/wgsl/elementwise.js), whose float32 functions it shares; float64 is calculated in
// f64 (math64.js), and a comparison of float64 with anything in f64. A new element-wise op needs
// an entry here to run on this backend.

import { getDType, integerRange, promote } from "../../../core/dtype/index.js";
import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { canEmitWith, quotientDType, ROUNDED } from "../../gpu/elementwise.js";
import { broadcastSteps, offsetExpression, perElement } from "../../webgpu/wgsl/indexing.js";
import { layoutOf, supports } from "../dtypes.js";
import { isFiniteOf, isNaNOf } from "./f64.js";
import { Shader, ZERO } from "./shader.js";

// A float32 with its subnormal numbers as 0, for comparisons, as WebGPU's (a GPU may compare them
// as 0 or not).
const flushed = (x) => `select(${x}, 0.0, (bitcast<u32>(${x}) & 0x7fffffffu) < 0x00800000u)`;

// The type two operands are compared in: f64 where one is, f32 where one is, else their own.
function comparedIn(shader, a, b) {
    const types = [shader.computeOf(a.dtype), shader.computeOf(b.dtype)];
    return ["f64", "f32"].find((type) => types.includes(type)) ?? (types[0] === types[1] ? types[0] : null);
}

// a > b for operands of any dtypes, exact where the host's comparison is.
function compare(shader, a, b) {
    const type = comparedIn(shader, a, b);
    if (type === "f64") {
        return `${shader.widen(a.name, a.dtype, "f64")} > ${shader.widen(b.name, b.dtype, "f64")}`;
    }
    if (type === "f32") {
        return `${flushed(shader.widen(a.name, a.dtype, "f32"))} > ${flushed(shader.widen(b.name, b.dtype, "f32"))}`;
    }
    if (type !== null) {
        return `${a.name} > ${b.name}`;
    }
    // A signed and an unsigned integer: compared as numbers, not as bits.
    return shader.computeOf(a.dtype) === "i32"
        ? `(${a.name} > 0i && bitcast<u32>(${a.name}) > ${b.name})`
        : `(${b.name} < 0i || ${a.name} > bitcast<u32>(${b.name}))`;
}

// a == b for operands of any dtypes, as numbers: false for NaN.
function equality(shader, a, b) {
    const type = comparedIn(shader, a, b);
    if (type === "f64") {
        const x = shader.widen(a.name, a.dtype, "f64");
        return `(${x} == ${shader.widen(b.name, b.dtype, "f64")} && !${isNaNOf(x, "f64")})`;
    }
    if (type === "f32") {
        const x = shader.widen(a.name, a.dtype, "f32");
        return `(${flushed(x)} == ${flushed(shader.widen(b.name, b.dtype, "f32"))} && (bitcast<u32>(${x}) & 0x7fffffffu) <= 0x7f800000u)`;
    }
    if (type !== null) {
        return `${a.name} == ${b.name}`;
    }
    return shader.computeOf(a.dtype) === "i32" ? `(${a.name} >= 0i && bitcast<u32>(${a.name}) == ${b.name})` : `(${b.name} >= 0i && ${a.name} == bitcast<u32>(${b.name}))`;
}

const isFloat = (type) => type === "f32" || type === "f64";
const suffix = (type) => (type === "f64" ? "F64" : "F32");

// A float function of one operand (floor, ...); an integer is its own result.
const onFloats = (name) => ([a], dtype, shader) => (isFloat(shader.computeOf(dtype)) ? `${name}(${operand(shader, a, dtype)})` : operand(shader, a, dtype));

// A function of math.js or math64.js on floats, by the result's type.
const mathOf = (name, ...extra) => (operands, dtype, shader) => {
    const type = shader.computeOf(dtype);
    return shader.math(`${name}${suffix(type)}`, ...operands.map((each) => operand(shader, each, dtype)), ...extra);
};

// The expression of each op, from its operands ({ name, dtype }), the result's dtype and the
// shader, in the type the result is calculated in, before it is rounded to the result's dtype.
const EXPRESSION = {
    "add": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} + ${operand(shader, b, dtype)}`,
    "sub": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} - ${operand(shader, b, dtype)}`,
    "mul": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} * ${operand(shader, b, dtype)}`,
    // f32 through divF32, which a GPU's a * (1 / b) cannot make 0 for a large b.
    "div": ([a, b], dtype, shader) => (shader.computeOf(dtype) === "f32"
        ? shader.math("divF32", operand(shader, a, dtype), operand(shader, b, dtype))
        : `${operand(shader, a, dtype)} / ${operand(shader, b, dtype)}`),
    "greater": ([a, b], dtype, shader) => `select(0u, 1u, ${compare(shader, a, b)})`,
    "maximum": ([a, b], dtype, shader) => shader.max(operand(shader, a, dtype), operand(shader, b, dtype), shader.computeOf(dtype)),
    "minimum": ([a, b], dtype, shader) => shader.min(operand(shader, a, dtype), operand(shader, b, dtype), shader.computeOf(dtype)),
    "neg": ([a], dtype, shader) => {
        const type = shader.computeOf(dtype);
        return isFloat(type) ? `-${operand(shader, a, dtype)}` : `(${ZERO[type]} - ${operand(shader, a, dtype)})`;
    },
    "abs": ([a], dtype, shader) => (shader.computeOf(dtype) === "u32" ? operand(shader, a, dtype) : `abs(${operand(shader, a, dtype)})`),
    "relu": ([a], dtype, shader) => shader.relu(operand(shader, a, dtype), shader.computeOf(dtype)),
    "sqrt": ([a], dtype, shader) => `sqrt(${operand(shader, a, dtype)})`,
    "exp": mathOf("exp"),
    "log": mathOf("log"),
    "tanh": ([a], dtype, shader) => shader.tanh(operand(shader, a, dtype), shader.computeOf(dtype)),
    "pow": mathOf("pow"),
    "sin": mathOf("trig", "false"),
    "cos": mathOf("trig", "true"),
    "erf": mathOf("erf"),
    "log1p": mathOf("log1p"),
    "expm1": mathOf("expm1"),
    "mod": ([a, b], dtype, shader) => {
        const [x, y] = [operand(shader, a, dtype), operand(shader, b, dtype)];
        const type = shader.computeOf(dtype);
        if (type === "u32") {
            return `(${x} % max(${y}, 1u))`;
        }
        return shader.math(type === "i32" ? "modI32" : `mod${suffix(type)}`, x, y);
    },
    "floor": onFloats("floor"),
    "ceil": onFloats("ceil"),
    // Halfway cases to the even integer, as on the host.
    "round": onFloats("round"),
    // As Math.sign: -0 stays -0 and NaN stays NaN.
    "sign": ([a], dtype, shader) => {
        const x = operand(shader, a, dtype);
        const type = shader.computeOf(dtype);
        if (isFloat(type)) {
            return `select(select(${x}, ${type}(-1.0), ${x} < 0.0), ${type}(1.0), ${x} > 0.0)`;
        }
        return type === "i32" ? `sign(${x})` : `min(${x}, 1u)`;
    },
    "equal": ([a, b], dtype, shader) => `select(0u, 1u, ${equality(shader, a, b)})`,
    "logicalAnd": ([a, b]) => `select(0u, 1u, ${a.name} != 0u && ${b.name} != 0u)`,
    "logicalOr": ([a, b]) => `select(0u, 1u, ${a.name} != 0u || ${b.name} != 0u)`,
    "logicalNot": ([a]) => `select(0u, 1u, ${a.name} == 0u)`,
    // On the bits; an integer is never NaN, and always finite.
    "isNaN": ([a], dtype, shader) => (isFloat(shader.computeOf(a.dtype)) ? `select(0u, 1u, ${isNaNOf(a.name, shader.computeOf(a.dtype))})` : "0u"),
    "isFinite": ([a], dtype, shader) => (isFloat(shader.computeOf(a.dtype)) ? `select(0u, 1u, ${isFiniteOf(a.name, shader.computeOf(a.dtype))})` : "1u"),
    "select": ([condition, a, b], dtype, shader) => `select(${operand(shader, b, dtype)}, ${operand(shader, a, dtype)}, ${condition.name} != 0u)`,
    "cast": ([a], dtype, shader) => shader.convert(a.name, a.dtype, dtype),
    // Calculated in the float and rounded once, within the precision promised of its decomposition.
    "sigmoid": ([a], dtype, shader) => shader.sigmoid(operand(shader, a, dtype), shader.computeOf(dtype)),
    // (x - mean) / sqrt(spread) * scale + offset, the quotient as div's (divF32 for f32), within
    // the precision promised on a GPU of its decomposition.
    "normalizeWith": ([x, scale, offset, mean, spread], dtype, shader) => {
        const [a, s, o, m, v] = [x, scale, offset, mean, spread].map((value) => operand(shader, value, dtype));
        const [deviation, root] = [`(${a} - ${m})`, `sqrt(${v})`];
        const quotient = shader.computeOf(dtype) === "f32" ? shader.math("divF32", deviation, root) : `(${deviation} / ${root})`;
        return `(${quotient} * ${s} + ${o})`;
    },
    // The quotient in float64 where the operands promote to it (as the host's), else in f32
    // through divF32 rounded as the host's kernel (quotientDType()), then rounded to the code.
    "quantize": ([x, scale], dtype, shader) => {
        const { smallest, largest } = integerRange(dtype);
        const type = shader.computeOf(dtype);
        const wide = getDType(promote(x.dtype, scale.dtype)).name === "float64";
        const quotient = wide
            ? `${shader.widen(x.name, x.dtype, "f64")} / ${shader.widen(scale.name, scale.dtype, "f64")}`
            : shader.round(shader.math("divF32", shader.widen(x.name, x.dtype, "f32"), shader.widen(scale.name, scale.dtype, "f32")), quotientDType(x.dtype, scale.dtype));
        const code = shader.quantize(quotient, smallest, largest, wide ? "f64" : "f32");
        // Where f32 cannot hold the largest code (int32, uint32), saturate in the integer.
        return wide || Math.fround(largest) === largest
            ? `${type}(${code})`
            : `select(${type}(${code}), ${largest}${type === "i32" ? "i" : "u"}, ${code} >= ${Math.fround(largest)}.0)`;
    }
};

function operand(shader, { name, dtype }, resultDType) {
    return shader.widen(name, dtype, shader.computeOf(resultDType));
}

/** The element-wise ops the emitter has code for: each also gets a kernel of its own (index.js). */
export function elementwiseOps() {
    return Object.keys(EXPRESSION);
}

// The device kernels are offered for: one with every optional feature (as dtypes.js decides).
const widest = (dtype) => layoutOf(dtype, { "float64": true, "float16": true, "int16": true, "int8": true });

// True if the emitter has code for an instruction: a known op, on dtypes the device holds, whose
// result the GPU calculates exactly (supports() in ../dtypes.js).
export const canEmit = canEmitWith(EXPRESSION, supports, widest);

/**
 * The compute shader of a fused group for concrete shapes, as WebGPU's (its `aliases`: inputs
 * read from an output's buffer; `packed`: inputs held packed). `target`: the device's.
 * Returns { source, workgroups, count }; the shader binds the group's inputs, then its outputs.
 */
export function elementwiseShader(group, values, shapes, target) {
    const shader = new Shader(target);
    const resultShape = shapes[group.members[0].output];
    const count = sizeOf(resultShape);
    const main = perElement(count, shader.maxWorkgroups);
    const aliases = group.aliases ?? new Map();
    const bound = group.inputs.filter((input) => !aliases.has(input));
    const packed = group.packed ?? new Map();
    const lines = shader.buffers(bound.map((input) => values[input].dtype), group.outputs.map((output) => values[output].dtype), new Map(bound.flatMap((input, position) => (packed.has(input) ? [[position, packed.get(input)]] : []))));
    lines.push("", ...main.lines);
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
        const array = aliases.has(input) ? `output${group.outputs.indexOf(aliases.get(input))}` : `input${bound.indexOf(input)}`;
        lines.push(`    let r${position} = ${packed.has(input) ? shader.unpacked(array, index, packed.get(input), dtype) : shader.load(`${array}[${index}]`, dtype)};`);
        operands.set(input, { "name": `r${position}`, dtype });
    });
    lines.push(...memberLines(shader, group.members, values, operands));
    group.outputs.forEach((output, position) => lines.push(`    output${position}[i] = ${shader.store(operands.get(output).name, values[output].dtype)};`));
    lines.push("}");
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

/**
 * The lines that calculate a group's members, `let v<position><suffix> = ...;`, from `operands`
 * (value -> { name, dtype }: the group's inputs as loaded), to which each member's value is added.
 * A product's kernel that finishes its results with a group's work (finished-products.js) runs
 * them once for each value it stores, a suffix each.
 */
export function memberLines(shader, members, values, operands, suffix = "") {
    return members.map((member, position) => {
        const dtype = values[member.output].dtype;
        const expression = EXPRESSION[member.op](member.inputs.map((input) => operands.get(input)), dtype, shader);
        operands.set(member.output, { "name": `v${position}${suffix}`, dtype });
        return `    let v${position}${suffix} = ${ROUNDED.has(member.op) ? expression : shader.round(expression, dtype)};`;
    });
}
