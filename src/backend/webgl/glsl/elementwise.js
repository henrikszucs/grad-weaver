// The element-wise emitter of the WebGL backends: turns a fused group of element-wise instructions
// (see core/compiler/fusion.js) into fragment shaders, in either dialect (dialect.js). EXPRESSION
// holds the GLSL of each op, on float32 values (the dtype the devices hold for now): an
// element-wise op needs an entry here, as in the WGSL emitter's table, to run on WebGL. Up to
// maxDrawBuffers outputs are drawn at once; a group with more is drawn again for the rest.

import { getDType } from "../../../core/dtype/index.js";
import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { Glsl } from "./dialect.js";
import { offset } from "./indexing.js";

// The expression of each op on float operands (identifiers), and the Glsl, whose helper functions
// it may use. Results are float32, as the operands.
const EXPRESSION = {
    "add": ([a, b]) => `${a} + ${b}`,
    "sub": ([a, b]) => `${a} - ${b}`,
    "mul": ([a, b]) => `${a} * ${b}`,
    "div": ([a, b]) => `${a} / ${b}`,
    "maximum": ([a, b], glsl) => `${glsl.use("maxF32")}(${a}, ${b})`,
    "minimum": ([a, b], glsl) => `${glsl.use("minF32")}(${a}, ${b})`,
    "neg": ([a]) => `-${a}`,
    "abs": ([a]) => `abs(${a})`,
    // Written so that NaN stays NaN, as on the host.
    "relu": ([a]) => `(${a} < 0.0 ? 0.0 : ${a})`,
    "sqrt": ([a]) => `sqrt(${a})`,
    "exp": ([a]) => `exp(${a})`,
    "log": ([a]) => `log(${a})`,
    "tanh": ([a], glsl) => `${glsl.use("tanhF32")}(${a})`,
    "sigmoid": ([a], glsl) => `${glsl.use("sigmoidF32")}(${a})`,
    // float32 to float32.
    "cast": ([a]) => a
};

const isFloat32 = (dtype) => getDType(dtype).name === "float32";

/** The element-wise ops the emitter has code for: each also gets a kernel of its own (kernels/). */
export function elementwiseOps() {
    return Object.keys(EXPRESSION);
}

// True if the emitter has code for an instruction: a known op, all of whose values are float32.
export function canEmit(instruction, program) {
    const { values } = program;
    return Object.hasOwn(EXPRESSION, instruction.op)
        && [instruction.output, ...instruction.inputs].every((index) => isFloat32(values[index].dtype));
}

/**
 * The fragment shaders of a fused group for concrete shapes, each drawing some of its outputs.
 * - group:  a fused unit (see core/compiler/fusion.js)
 * - values: the program's values
 * - shapes: value index -> concrete shape
 * - target: { version, maxTextureSize, maxDrawBuffers } of the device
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
        // Value index -> the identifier that holds its element i.
        const operands = new Map();
        group.inputs.forEach((input, position) => {
            const shape = shapes[input];
            let index = offset(glsl, "i", resultShape, broadcastSteps(shape, resultShape));
            if (sameShape(shape, resultShape)) {
                index = "i";
            } else if (sizeOf(shape) === 1) {
                index = glsl.literal(0);
            }
            body.push(`float r${position} = input${position}_at(${index});`);
            operands.set(input, `r${position}`);
        });
        group.members.forEach((member, position) => {
            body.push(`float v${position} = ${EXPRESSION[member.op](member.inputs.map((input) => operands.get(input)), glsl)};`);
            operands.set(member.output, `v${position}`);
        });
        const inputs = group.inputs.map((input) => ({ "count": sizeOf(shapes[input]), "dtype": values[input].dtype }));
        const results = outputs.map((position) => ({ "value": operands.get(group.outputs[position]), "dtype": values[group.outputs[position]].dtype }));
        return { "source": glsl.source({ inputs, count, body, results }), outputs };
    });
    return { shaders, count };
}
