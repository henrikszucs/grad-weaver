// The element-wise emitter: turns a fused group of element-wise instructions (see
// core/compiler/fusion.js) into one compute shader. EXPRESSION holds the WGSL of each op: a new
// element-wise op needs an entry there to run on the GPU.

import { integerRange } from "../../../core/dtype/index.js";
import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { canEmitWith, quotientDType, ROUNDED } from "../../gpu/elementwise.js";
import { layoutOf, supports } from "../dtypes.js";
import { broadcastSteps, offsetExpression, perElement } from "./indexing.js";
import { Shader, ZERO } from "./shader.js";

// A float with its subnormal numbers as 0, from the bits, for the comparisons: a GPU may compare
// them as 0 or not, and SwiftShader did each in one run (lessEqual, greater(b, a) || equal(a, b)
// unfused, was false for 0 and 1e-40); flushed, every comparison is the same everywhere, as the
// host's on flushed inputs.
const flushed = (x) => `select(${x}, 0.0, (bitcast<u32>(${x}) & 0x7fffffffu) < 0x00800000u)`;

// a > b for operands of any dtypes, exact where the host's comparison is.
function compare(shader, a, b) {
    const left = shader.computeOf(a.dtype);
    const right = shader.computeOf(b.dtype);
    if (left === "f32" || right === "f32") {
        return `${flushed(shader.widen(a.name, a.dtype, "f32"))} > ${flushed(shader.widen(b.name, b.dtype, "f32"))}`;
    }
    if (left === right) {
        return `${a.name} > ${b.name}`;
    }
    // A signed and an unsigned integer: compared as numbers, not as bits.
    return left === "i32"
        ? `(${a.name} > 0i && bitcast<u32>(${a.name}) > ${b.name})`
        : `(${b.name} < 0i || ${a.name} > bitcast<u32>(${b.name}))`;
}

// a == b for operands of any dtypes, as numbers: false for NaN (tested on the bits, because WGSL
// may assume that there is none).
function equality(shader, a, b) {
    const left = shader.computeOf(a.dtype);
    const right = shader.computeOf(b.dtype);
    if (left === "f32" || right === "f32") {
        const x = shader.widen(a.name, a.dtype, "f32");
        return `(${flushed(x)} == ${flushed(shader.widen(b.name, b.dtype, "f32"))} && (bitcast<u32>(${x}) & 0x7fffffffu) <= 0x7f800000u)`;
    }
    if (left === right) {
        return `${a.name} == ${b.name}`;
    }
    return left === "i32" ? `(${a.name} >= 0i && bitcast<u32>(${a.name}) == ${b.name})` : `(${b.name} >= 0i && ${a.name} == bitcast<u32>(${b.name}))`;
}

// A float function of one operand (floor, ...); an integer is its own result.
const onFloats = (name) => ([a], dtype, shader) => (shader.computeOf(dtype) === "f32" ? `${name}(${operand(shader, a, dtype)})` : operand(shader, a, dtype));

// The expression of each op, from its operands ({ name, dtype }: identifiers), the dtype of its
// result and the shader, in the type the result is calculated in, before it is rounded to the
// result's dtype. Operands are first converted to that type, as the host calculates on the
// numbers and stores the result in the result's dtype.
const EXPRESSION = {
    "add": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} + ${operand(shader, b, dtype)}`,
    "sub": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} - ${operand(shader, b, dtype)}`,
    // Integer products wrap in WGSL, as Math.imul does.
    "mul": ([a, b], dtype, shader) => `${operand(shader, a, dtype)} * ${operand(shader, b, dtype)}`,
    // Floats through divF32 (math.js), which a GPU's a * (1 / b) cannot make 0 for a large b.
    "div": ([a, b], dtype, shader) => (shader.computeOf(dtype) === "f32"
        ? shader.math("divF32", operand(shader, a, dtype), operand(shader, b, dtype))
        : `${operand(shader, a, dtype)} / ${operand(shader, b, dtype)}`),
    "greater": ([a, b], dtype, shader) => `select(0u, 1u, ${compare(shader, a, b)})`,
    // As Math.max and Math.min, also for NaN and signed zeros (see Shader.max()); exact.
    "maximum": ([a, b], dtype, shader) => shader.max(operand(shader, a, dtype), operand(shader, b, dtype), shader.computeOf(dtype)),
    "minimum": ([a, b], dtype, shader) => shader.min(operand(shader, a, dtype), operand(shader, b, dtype), shader.computeOf(dtype)),
    "neg": ([a], dtype, shader) => {
        const type = shader.computeOf(dtype);
        return type === "f32" ? `-${operand(shader, a, dtype)}` : `(${ZERO[type]} - ${operand(shader, a, dtype)})`;
    },
    "abs": ([a], dtype, shader) => (shader.computeOf(dtype) === "u32" ? operand(shader, a, dtype) : `abs(${operand(shader, a, dtype)})`),
    // NaN and -0 kept, as on the host (see the shader's relu()).
    "relu": ([a], dtype, shader) => shader.relu(operand(shader, a, dtype), shader.computeOf(dtype)),
    "sqrt": ([a], dtype, shader) => `sqrt(${operand(shader, a, dtype)})`,
    // At their limits as the host's (see math.js).
    "exp": ([a], dtype, shader) => shader.math("expF32", operand(shader, a, dtype)),
    "log": ([a], dtype, shader) => shader.math("logF32", operand(shader, a, dtype)),
    // Not WGSL's tanh, which is inaccurate on some GPUs and gives NaN on others (see TANH_F32).
    "tanh": ([a], dtype, shader) => shader.tanh(operand(shader, a, dtype)),
    // pow, sin, cos, erf, log1p, expm1 and the floored remainder of floats and of i32 as math.js
    // calculates them: WGSL lacks some, and the others are not accurate enough everywhere.
    "pow": ([a, b], dtype, shader) => shader.math("powF32", operand(shader, a, dtype), operand(shader, b, dtype)),
    "sin": ([a], dtype, shader) => shader.math("trigF32", operand(shader, a, dtype), "false"),
    "cos": ([a], dtype, shader) => shader.math("trigF32", operand(shader, a, dtype), "true"),
    "erf": ([a], dtype, shader) => shader.math("erfF32", operand(shader, a, dtype)),
    "log1p": ([a], dtype, shader) => shader.math("log1pF32", operand(shader, a, dtype)),
    "expm1": ([a], dtype, shader) => shader.math("expm1F32", operand(shader, a, dtype)),
    "mod": ([a, b], dtype, shader) => {
        const [x, y] = [operand(shader, a, dtype), operand(shader, b, dtype)];
        const type = shader.computeOf(dtype);
        return type === "u32" ? `(${x} % max(${y}, 1u))` : shader.math(type === "f32" ? "modF32" : "modI32", x, y);
    },
    "floor": onFloats("floor"),
    "ceil": onFloats("ceil"),
    // Halfway cases to the even integer, as on the host.
    "round": onFloats("round"),
    // As Math.sign: -0 stays -0 and NaN stays NaN, being neither above nor below 0.
    "sign": ([a], dtype, shader) => {
        const x = operand(shader, a, dtype);
        return { "f32": `select(select(${x}, -1.0, ${x} < 0.0), 1.0, ${x} > 0.0)`, "i32": `sign(${x})`, "u32": `min(${x}, 1u)` }[shader.computeOf(dtype)];
    },
    "equal": ([a, b], dtype, shader) => `select(0u, 1u, ${equality(shader, a, b)})`,
    "logicalAnd": ([a, b]) => `select(0u, 1u, ${a.name} != 0u && ${b.name} != 0u)`,
    "logicalOr": ([a, b]) => `select(0u, 1u, ${a.name} != 0u || ${b.name} != 0u)`,
    "logicalNot": ([a]) => `select(0u, 1u, ${a.name} == 0u)`,
    // On the bits; an integer is never NaN, and always finite.
    "isNaN": ([a], dtype, shader) => (shader.computeOf(a.dtype) === "f32" ? `select(0u, 1u, (bitcast<u32>(${a.name}) & 0x7fffffffu) > 0x7f800000u)` : "0u"),
    "isFinite": ([a], dtype, shader) => (shader.computeOf(a.dtype) === "f32" ? `select(0u, 1u, (bitcast<u32>(${a.name}) & 0x7fffffffu) < 0x7f800000u)` : "1u"),
    "select": ([condition, a, b], dtype, shader) => `select(${operand(shader, b, dtype)}, ${operand(shader, a, dtype)}, ${condition.name} != 0u)`,
    // Rounds by itself (see Shader.convert()).
    "cast": ([a], dtype, shader) => shader.convert(a.name, a.dtype, dtype),
    // A composite op: calculated in f32 and rounded once, which is within the precision promised
    // on a GPU of its decomposition, which rounds each step.
    "sigmoid": ([a], dtype, shader) => shader.sigmoid(operand(shader, a, dtype)),
    // (x - mean) / sqrt(spread) * scale + offset, the quotient as div's (divF32 for f32), within
    // the precision promised on a GPU of its decomposition.
    "normalizeWith": ([x, scale, offset, mean, spread], dtype, shader) => {
        const [a, s, o, m, v] = [x, scale, offset, mean, spread].map((value) => operand(shader, value, dtype));
        const [deviation, root] = [`(${a} - ${m})`, `sqrt(${v})`];
        const quotient = shader.computeOf(dtype) === "f32" ? shader.math("divF32", deviation, root) : `(${deviation} / ${root})`;
        return `(${quotient} * ${s} + ${o})`;
    },
    // The quotient in f32 through divF32 (a scale of 2^126 or more made it 0 where a GPU divides
    // as a * (1 / b)), rounded as the host's kernel calculates it (quotientDType()). WGSL
    // divides to within 2.5 units in the last place, so a quotient that close to a halfway point
    // can give the next code; with a power of two as the scale, the codes are the host's.
    "quantize": ([x, scale], dtype, shader) => {
        const { smallest, largest } = integerRange(dtype);
        const quotient = shader.round(shader.math("divF32", shader.widen(x.name, x.dtype, "f32"), shader.widen(scale.name, scale.dtype, "f32")), quotientDType(x.dtype, scale.dtype));
        const type = shader.computeOf(dtype);
        const code = `${type}(${shader.quantize(quotient, smallest, largest)})`;
        // Where f32 cannot hold the largest code (int32, uint32), the bound is the next power of
        // two, which WGSL converts to the largest f32 below it: saturate in the integer instead.
        return Math.fround(largest) === largest
            ? code
            : `select(${code}, ${largest}${type === "i32" ? "i" : "u"}, ${shader.quantize(quotient, smallest, largest)} >= ${Math.fround(largest)}.0)`;
    }
};

function operand(shader, { name, dtype }, resultDType) {
    return shader.widen(name, dtype, shader.computeOf(resultDType));
}

/** The element-wise ops the emitter has code for: each also gets a kernel of its own (kernels/). */
export function elementwiseOps() {
    return Object.keys(EXPRESSION);
}

// True if the emitter has code for an instruction: a known op, on dtypes the device holds,
// whose result the GPU can calculate exactly (see supports() in dtypes.js).
export const canEmit = canEmitWith(EXPRESSION, supports, layoutOf);

/**
 * The compute shader of a fused group for concrete shapes.
 * - group:  a fused unit (see core/compiler/fusion.js); `packed`, its inputs held packed: value
 *           index -> bits
 * - values: the program's values
 * - shapes: value index -> concrete shape
 * - target: { f16, maxWorkgroups } of the device
 * Returns { source, workgroups, count }. The shader binds the group's inputs, then its outputs.
 */
export function elementwiseShader(group, values, shapes, target) {
    const shader = new Shader(target);
    const resultShape = shapes[group.members[0].output];
    const count = sizeOf(resultShape);
    const main = perElement(count, shader.maxWorkgroups);
    // An input that is also an output's buffer (an assignment in place, group.aliases) has no
    // binding of its own: it is read from the output's, before anything is written.
    const aliases = group.aliases ?? new Map();
    const bound = group.inputs.filter((input) => !aliases.has(input));
    // Inputs the device holds packed, which are unpacked as they are loaded (executable/packed-reads.js).
    const packed = group.packed ?? new Map();
    const lines = shader.buffers(bound.map((input) => values[input].dtype), group.outputs.map((output) => values[output].dtype), new Map(bound.flatMap((input, position) => (packed.has(input) ? [[position, packed.get(input)]] : []))));
    lines.push(
        "",
        ...main.lines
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
        const array = aliases.has(input) ? `output${group.outputs.indexOf(aliases.get(input))}` : `input${bound.indexOf(input)}`;
        lines.push(`    let r${position} = ${packed.has(input) ? shader.unpacked(array, index, packed.get(input), dtype) : shader.load(`${array}[${index}]`, dtype)};`);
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
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}
