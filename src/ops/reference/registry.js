// The registry of reference kernels, one per primitive op, and what a kernel is (see
// defineReferenceKernel). The kernel files of this folder register themselves here; index.js
// loads them all.

import { getDType } from "../../core/dtype/index.js";
import { sizeOf } from "../../core/graph/shape.js";

const kernels = new Map();

/**
 * Registers the reference kernel of an op. A kernel is `(inputs, attrs, output) => values`:
 * - inputs: [{ data, shape, dtype }] with real (not symbolic) shapes
 * - attrs:  the node's attributes
 * - output: { shape, dtype } of the result, and optionally `data`: a typed array of the
 *           right type and length to write the result into (its old contents are garbage)
 * - values: a typed array in the host representation of output.dtype. A kernel that was given
 *           output.data usually returns it, but may return another array (the caller copies).
 * Kernels never change their inputs.
 */
export function defineReferenceKernel(op, run) {
    if (kernels.has(op)) {
        throw new Error(`Op "${op}" already has a reference kernel.`);
    }
    kernels.set(op, run);
}

export function hasReferenceKernel(op) {
    return kernels.has(op);
}

export function getReferenceKernel(op) {
    const kernel = kernels.get(op);
    if (!kernel) {
        throw new Error(`Op "${op}" has no reference kernel.`);
    }
    return kernel;
}

// The array a kernel writes its result into: output.data if the caller gave one, else a new one.
export function allocate(output) {
    return output.data ?? new (getDType(output.dtype).array)(sizeOf(output.shape));
}
