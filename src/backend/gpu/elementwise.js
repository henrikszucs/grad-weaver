// What the element-wise emitters of the GPU backends share (webgpu/wgsl/elementwise.js,
// webgl/glsl/elementwise.js), each with its own table of expressions: which instructions an
// emitter has code for, the ops whose expressions need no rounding or only take operands of the
// result's dtype, which fused units read through views, a kernel's node as a fused group of one
// instruction, and the dtype quantize's quotient is rounded to.

import { getDType, promote } from "../../core/dtype/index.js";

// Composite ops whose expression holds only where every operand has the result's dtype.
export const SAME_DTYPE = new Set(["sigmoid"]);

// Ops whose expression is already a value of the result's dtype.
export const ROUNDED = new Set(["greater", "equal", "logicalAnd", "logicalOr", "logicalNot", "isNaN", "isFinite", "cast"]);

/**
 * The generator's canEmit(instruction, program) of an emitter whose table of expressions is
 * `expressions` (op -> expression): true for a known op, on dtypes the device holds
 * (`layoutOf(dtype)` is not null), whose result the GPU calculates exactly (`supports(op, dtype)`
 * is not null), and for an op of SAME_DTYPE, on floats of the result's dtype only.
 */
export function canEmitWith(expressions, supports, layoutOf) {
    return (instruction, program) => {
        const { values } = program;
        const dtype = values[instruction.output].dtype;
        return Object.hasOwn(expressions, instruction.op)
            && supports(instruction.op, dtype) !== null
            && instruction.inputs.every((input) => layoutOf(values[input].dtype) !== null)
            && (!SAME_DTYPE.has(instruction.op) || (getDType(dtype).kind === "float" && instruction.inputs.every((input) => values[input].dtype === dtype)));
    };
}

/**
 * The generator's canView(unit) of the backends whose emitters load a group's inputs with
 * inputLines() (webgpu/wgsl/group-inputs.js): whether the kernel of a fused unit reads values
 * through views of slices (core/compiler/views.js). A plain group's does; one that finishes a
 * product, works out the work before a reduction, or a value's statistics loads its own.
 */
export function canView(unit) {
    return !unit.product && !unit.reduction && !unit.statistics;
}

/**
 * A kernel's node of the element-wise op `op` as a program of one instruction, so that the
 * emitter can read it: { group, values, shapes }, the fused group, its values (the node's inputs,
 * then its output) and their shapes.
 */
export function groupOfOne(op, node) {
    const values = [...node.inputs, node.output];
    const inputs = node.inputs.map((_, index) => index);
    const group = { "members": [{ op, inputs, "output": node.inputs.length, "attrs": node.attrs }], inputs, "outputs": [node.inputs.length] };
    return { group, values, "shapes": values.map((value) => value.shape) };
}

// The dtype quantize's quotient of `x` by `scale` (dtypes) is rounded to, as the host's kernel
// calculates it: in the array of the dtype they promote to, float16 for two float16 operands,
// float32 for packed floats.
export const quotientDType = (x, scale) => (getDType(promote(x, scale)).array === Float16Array ? "float16" : "float32");
