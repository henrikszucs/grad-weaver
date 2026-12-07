// Reference kernels of the reductions (ops/definitions/reduce.js): each result element combines
// the elements of x that an index map (util.js) sends to it. argMax walks each row along its axis.

import { getDType, integerRange } from "../../core/dtype/index.js";
import { normalizeAxes, sizeOf } from "../../core/graph/shape.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { around, keptSteps, offsetMap, wrapsAt32Bits } from "./util.js";

function reduce(mean) {
    return ([x], attrs, output) => {
        const reduced = new Set(normalizeAxes(attrs.axes, x.shape.length));
        const map = offsetMap(x.shape, keptSteps(x.shape, reduced));

        // Summed in double precision, then rounded once when stored.
        const sums = new Float64Array(sizeOf(output.shape));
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
    const map = offsetMap(x.shape, keptSteps(x.shape, reduced));

    // Starts from the smallest value, which is also the result for an axis of size 0.
    const { kind } = getDType(output.dtype);
    const smallest = kind === "float" ? -Infinity : (kind === "int" ? integerRange(output.dtype).smallest : 0);
    const largest = new Float64Array(sizeOf(output.shape)).fill(smallest);
    // Math.max: NaN wins, and +0 is larger than -0.
    for (let i = 0; i < x.data.length; i++) {
        largest[map[i]] = Math.max(largest[map[i]], x.data[i]);
    }
    const result = allocate(output);
    result.set(largest);
    return result;
});

// A later element takes the place of the largest so far only if it is larger, or NaN; after a NaN
// nothing does. -0 and +0 are equal, so the first of them stays.
defineReferenceKernel("argMax", ([x], { axis }, output) => {
    const [outer, length, inner] = around(x.shape, axis);
    const result = allocate(output);
    for (let o = 0; o < outer; o++) {
        for (let k = 0; k < inner; k++) {
            const first = o * length * inner + k;
            let index = 0;
            let largest = x.data[first];
            for (let j = 1; j < length && largest === largest; j++) {
                const value = x.data[first + j * inner];
                if (value > largest || value !== value) {
                    index = j;
                    largest = value;
                }
            }
            result[o * inner + k] = index;
        }
    }
    return result;
});
