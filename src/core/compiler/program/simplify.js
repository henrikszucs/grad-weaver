// The exact simplifications of a program (index.js has the promise they keep): an op that does
// nothing is replaced by the value it would pass on, and an op that can be said more simply is.
// A new rule goes into simplifyOnce(), and only if it is exact for NaN, -0 and every dtype,
// including the packed ones, which saturate.

import { transposeAxes } from "../../../ops/definitions/shape.js";
import { getOp } from "../../../ops/registry.js";
import { getDType } from "../../dtype/index.js";
import { sameShape } from "../../graph/shape.js";

/**
 * The simplest form of the work { op, attrs, inputs } whose result is `output` ({ shape,
 * dtype }) in `program` (the ProgramBuilder): the index of an existing value if the work does
 * nothing, else the work itself or simpler work in its place. A simplification can enable
 * another (a reshape of a reshape of a reshape), so the rules apply until none does.
 */
export function simplify(program, work, output) {
    let current = work;
    for (;;) {
        const simpler = simplifyOnce(program, current.op, current.attrs, current.inputs, output);
        if (simpler === null) {
            return current;
        }
        if (typeof simpler === "number") {
            return simpler;
        }
        current = simpler;
    }
}

// The shape an op gives for inputs of `shapes`, or null where its rule does not take them (the
// scale of quantize must broadcast to x, which a smaller x may not let it).
function shapeOrNull(op, shapes, attrs) {
    try {
        return getOp(op).shape(shapes, attrs);
    } catch {
        return null;
    }
}

// An element-wise op broadcasts its inputs itself, so an input that broadcastTo made larger can
// be given as it was, where the op's result keeps its shape: the op reads the same values. The
// broadcastTo then goes, if nothing else uses it, and with it a full-size copy.
function withoutBroadcast(program, op, attrs, inputs, output) {
    for (let position = 0; position < inputs.length; position++) {
        const producer = program.producerOf(inputs[position]);
        if (producer?.op !== "broadcastTo") {
            continue;
        }
        const smaller = inputs.with(position, producer.inputs[0]);
        const shape = shapeOrNull(op, smaller.map((index) => program.values[index].shape), attrs);
        if (shape !== null && sameShape(shape, output.shape)) {
            return { op, attrs, "inputs": smaller };
        }
    }
    return null;
}

// The rules. Each returns the index of an existing value if the op does nothing, a replacement
// { op, attrs, inputs } if it can be said more simply, or null.
function simplifyOnce(program, op, attrs, inputs, output) {
    const [a, b] = inputs;
    if (getOp(op).elementwise) {
        const simpler = withoutBroadcast(program, op, attrs, inputs, output);
        if (simpler !== null) {
            return simpler;
        }
    }
    switch (op) {
        case "mul":
            if (program.isScalar(b, 1) && program.sameAs(output, a)) {
                return a;
            }
            return program.isScalar(a, 1) && program.sameAs(output, b) ? b : null;
        case "div":
            return program.isScalar(b, 1) && program.sameAs(output, a) ? a : null;
        case "sub":
            // Not x + 0: that turns -0 into 0.
            return program.isScalar(b, 0) && program.sameAs(output, a) ? a : null;
        case "neg": {
            const inner = program.producerOf(a);
            // Not for packed dtypes: they saturate, so -(-x) is not always x.
            return inner?.op === "neg" && !getDType(output.dtype).packed && program.sameAs(output, inner.inputs[0]) ? inner.inputs[0] : null;
        }
        case "cast":
        case "broadcastTo":
        case "stopGradient":
            return program.sameAs(output, a) ? a : null;
        case "reshape": {
            if (program.sameAs(output, a)) {
                return a;
            }
            const inner = program.producerOf(a);
            return inner?.op === "reshape" ? { op, attrs, "inputs": [inner.inputs[0]] } : null;
        }
        case "transpose": {
            const inner = program.producerOf(a);
            if (inner?.op !== "transpose") {
                return null;
            }
            const rank = output.shape.length;
            const outerAxes = transposeAxes(attrs.axes, rank);
            const innerAxes = transposeAxes(inner.attrs.axes, rank);
            // Result dimension d is input dimension innerAxes[outerAxes[d]].
            const undone = outerAxes.every((axis, dimension) => innerAxes[axis] === dimension);
            return undone ? inner.inputs[0] : null;
        }
        default:
            return null;
    }
}
