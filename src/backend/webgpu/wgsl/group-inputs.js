// The loads of a fused group's inputs in a generated kernel, as element i of the group's result
// reads them: broadcast, unpacked where the device holds an input packed, from an output's binding
// where the group assigns a variable in place, and through a view of a slice (its source read at
// the slice's offset: core/compiler/views.js). The element-wise emitters of "webgpu"
// (elementwise.js) and of "vulkan" (../../vulkan/kernels/elementwise.js) share them.

import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps, offsetExpression, viewIndex } from "./indexing.js";

/**
 * The lines that load what the members of `group` read, at concrete `shapes`, for a result of
 * `resultShape`: `let r<position> = ...;` for each input the members read (not a source read
 * through views alone), `let w<position> = ...;` for each value read through a view. Each loaded
 * value goes into `operands`, value -> { name, dtype }. `bound`: the inputs with a binding of
 * their own, in the order of the shader's (Shader.buffers()).
 */
export function inputLines(shader, group, values, shapes, resultShape, bound, operands) {
    const aliases = group.aliases ?? new Map();
    const packed = group.packed ?? new Map();
    const read = new Set(group.members.flatMap((member) => member.inputs));
    // The element of a value of `shape` that element i of the result reads.
    const at = (shape) => {
        if (sameShape(shape, resultShape)) {
            return "i";
        }
        return sizeOf(shape) === 1 ? "0u" : offsetExpression("i", resultShape, broadcastSteps(shape, resultShape));
    };
    const load = (input, index, dtype) => {
        const array = aliases.has(input) ? `output${group.outputs.indexOf(aliases.get(input))}` : `input${bound.indexOf(input)}`;
        return packed.has(input) ? shader.unpacked(array, index, packed.get(input), dtype) : shader.load(`${array}[${index}]`, dtype);
    };
    const lines = [];
    group.inputs.forEach((input, position) => {
        if (read.has(input)) {
            const { dtype } = values[input];
            lines.push(`    let r${position} = ${load(input, at(shapes[input]), dtype)};`);
            operands.set(input, { "name": `r${position}`, dtype });
        }
    });
    [...(group.views ?? new Map())].forEach(([value, view], position) => {
        const { dtype } = values[value];
        lines.push(`    let w${position} = ${load(view.source, viewIndex(at(shapes[value]), view, shapes), dtype)};`);
        operands.set(value, { "name": `w${position}`, dtype });
    });
    return lines;
}
