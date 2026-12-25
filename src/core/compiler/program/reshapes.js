// Element-wise work moved before a reshape (buildProgram()): an element-wise op that reads a value
// through a reshape works on the value before it, and the reshape follows, so that fusion, which
// groups work of one shape (fusion.js), takes the op into the group of the work before the reshape.
// GPT-2's queries, keys and values were a product, a pass that wrote them in float32 as [batch,
// 1,024, 768], a reshape to heads, [batch, 1,024, 12, 64], and a pass that cast those to bfloat16:
// now one pass, which the product's own kernel can do (compiler/epilogues.js). Only where every
// input of the result's size comes through a reshape from the same shape, and element-wise work
// made one of them, which the op then joins: an input of the result's shape of its own, or values
// that a reduction made (an optimizer's update of a variable from a reshaped gradient, whose
// learning rate's product would have gone to a kernel of its own), keep the op where it is, with
// the group after the reshape. Exact for every dtype: a reshape keeps every value, in its order.

import { getOp } from "../../../ops/registry.js";
import { sameShape } from "../../graph/shape.js";

/**
 * The shape an op's rule gives for inputs of `shapes`, or null where it does not take them (the
 * scale of quantize must broadcast to x, which a smaller x may not let it).
 */
export function shapeOrNull(op, shapes, attrs) {
    try {
        return getOp(op).shape(shapes, attrs);
    } catch {
        return null;
    }
}

/**
 * Where the element-wise `op` on `inputs` of `program` (the ProgramBuilder), whose result is
 * `output` ({ shape, dtype }), works before a reshape: { shape, inputs }, the shape it then works
 * in (that of the value which its first input made by a reshape to the result's shape was made
 * from) and the value each input reads there; or null where it does not. Every input must be made
 * so from a value of that shape, or be a single value of no more dimensions than that shape (a
 * scalar), an element-wise instruction must have made one of the values before the reshapes, and
 * the op's rule must give that shape for them.
 */
export function beforeReshape(program, op, attrs, inputs, output) {
    if (!getOp(op).elementwise) {
        return null;
    }
    const madeOf = (index) => {
        const made = program.producerOf(index);
        return made?.op === "reshape" && sameShape(program.values[index].shape, output.shape) ? made : null;
    };
    const first = inputs.map(madeOf).find((made) => made !== null);
    if (first === undefined) {
        return null;
    }
    const shape = program.values[first.inputs[0]].shape;
    const placed = [];
    // Whether element-wise work made a value before the reshapes.
    let joins = false;
    for (const index of inputs) {
        const value = program.values[index];
        const made = madeOf(index);
        if (made !== null && sameShape(program.values[made.inputs[0]].shape, shape)) {
            placed.push(made.inputs[0]);
            joins ||= program.producerOf(made.inputs[0])?.elementwise === true;
        } else if (value.shape.length <= shape.length && value.shape.every((size) => size === 1)) {
            placed.push(index);
        } else {
            return null;
        }
    }
    if (!joins) {
        return null;
    }
    const result = shapeOrNull(op, placed.map((index) => program.values[index].shape), attrs);
    return result !== null && sameShape(result, shape) ? { shape, "inputs": placed } : null;
}
