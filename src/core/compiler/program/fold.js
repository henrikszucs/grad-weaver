// Constant folding: work whose inputs are all constants is computed while the program is built,
// with the reference kernels, instead of at every step. Results of a narrow dtype are quantized,
// as the interpreter quantizes them.

import { getReferenceKernel, hasReferenceKernel } from "../../../ops/reference/index.js";
import { getDType } from "../../dtype/index.js";
import { BATCH } from "../../graph/batch.js";
import { sizeOf } from "../../graph/shape.js";

// Constants up to this many elements are computed while compiling.
const FOLD_LIMIT = 4096;

// True if an op on these inputs (value indices of `program`) is computed while compiling.
export function foldable(program, inputs, output) {
    return inputs.length > 0
        && inputs.every((index) => program.isConstant(index))
        && !output.shape.includes(BATCH)
        && sizeOf(output.shape) <= FOLD_LIMIT;
}

// Computes the work { op, attrs, inputs } on constants now. Returns the index of the new
// constant, or null.
export function fold(program, { op, attrs, inputs }, output) {
    if (!foldable(program, inputs, output) || !hasReferenceKernel(op)) {
        return null;
    }
    const result = { "shape": [...output.shape], "dtype": output.dtype };
    let data = getReferenceKernel(op)(inputs.map((index) => program.values[index]), attrs, result);
    const { packed } = getDType(output.dtype);
    if (packed) {
        data = packed.quantize(data);
    } else if (inputs.some((index) => program.values[index].data === data)) {
        data = data.slice();   // the kernel passed an input through
    }
    return program.addConstant(data, [...output.shape], output.dtype);
}
