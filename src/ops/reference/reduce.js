// Reference kernels of the reductions (ops/definitions/reduce.js): each result element combines
// the elements of x that an index map (util.js) sends to it.

import { getDType, integerRange } from "../../core/dtype/index.js";
import { normalizeAxes, sizeOf } from "../../core/graph/shape.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { offsetMap, stridesOf, wrapsAt32Bits } from "./util.js";

function reduce(mean) {
    return ([x], attrs, output) => {
        const reduced = new Set(normalizeAxes(attrs.axes, x.shape.length));
        const keptShape = x.shape.filter((_, axis) => !reduced.has(axis));
        const keptStrides = stridesOf(keptShape);
        // Moving along a reduced axis stays on the same result element.
        let kept = 0;
        const steps = x.shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++]));
        const map = offsetMap(x.shape, steps);

        // Summed in double precision, then rounded once when stored.
        const sums = new Float64Array(sizeOf(keptShape));
        if (!mean && wrapsAt32Bits(output.dtype)) {
            for (let i = 0; i < x.data.length; i++) {
                sums[map[i]] = (sums[map[i]] + x.data[i]) | 0;
            }
        } else {
            for (let i = 0; i < x.data.length; i++) {
                sums[map[i]] += x.data[i];
            }
        }
        if (mean) {
            const count = sizeOf(x.shape.filter((_, axis) => reduced.has(axis)));
            for (let i = 0; i < sums.length; i++) {
                sums[i] /= count;
            }
        }
        const result = allocate(output);
        result.set(sums);
        return result;
    };
}

defineReferenceKernel("reduceSum", reduce(false));
defineReferenceKernel("reduceMean", reduce(true));

defineReferenceKernel("reduceMax", ([x], attrs, output) => {
    const reduced = new Set(normalizeAxes(attrs.axes, x.shape.length));
    const keptShape = x.shape.filter((_, axis) => !reduced.has(axis));
    const keptStrides = stridesOf(keptShape);
    let kept = 0;
    const steps = x.shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++]));
    const map = offsetMap(x.shape, steps);

    // Starts from the smallest value, which is also the result for an axis of size 0.
    const { kind } = getDType(output.dtype);
    const smallest = kind === "float" ? -Infinity : (kind === "int" ? integerRange(output.dtype).smallest : 0);
    const largest = new Float64Array(sizeOf(keptShape)).fill(smallest);
    // Math.max: NaN wins, and +0 is larger than -0.
    for (let i = 0; i < x.data.length; i++) {
        largest[map[i]] = Math.max(largest[map[i]], x.data[i]);
    }
    const result = allocate(output);
    result.set(largest);
    return result;
});
