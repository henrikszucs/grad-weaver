// Reference kernels of takeAlong and addAlong (ops/definitions/along.js): a value seen as [outer,
// along, inner] around the axis, as util.js's loops see it, with an index for every position. An
// index that names no position picks zeros (takeAlong) and adds nothing (addAlong).

import { allocate, defineReferenceKernel } from "./registry.js";
import { around, wrapsAt32Bits } from "./util.js";

defineReferenceKernel("takeAlong", ([x, indices], { axis }, output) => {
    const [, length, inner] = around(x.shape, axis);
    const [outer, count] = around(indices.shape, axis);
    const result = allocate(output);
    for (let o = 0; o < outer; o++) {
        for (let j = 0; j < count; j++) {
            for (let k = 0; k < inner; k++) {
                const at = (o * count + j) * inner + k;
                const index = indices.data[at];
                result[at] = index >= 0 && index < length ? x.data[(o * length + index) * inner + k] : 0;
            }
        }
    }
    return result;
});

// Summed in double precision in the order of the indices along the axis, then rounded once when
// stored, as indexAdd's sums are (util.js).
defineReferenceKernel("addAlong", ([values, indices], { axis, size }, output) => {
    const [outer, count, inner] = around(values.shape, axis);
    const sums = new Float64Array(outer * size * inner);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let o = 0; o < outer; o++) {
        for (let j = 0; j < count; j++) {
            for (let k = 0; k < inner; k++) {
                const from = (o * count + j) * inner + k;
                const index = indices.data[from];
                if (index >= 0 && index < size) {
                    const to = (o * size + index) * inner + k;
                    const sum = sums[to] + values.data[from];
                    sums[to] = wrapped ? sum | 0 : sum;
                }
            }
        }
    }
    const result = allocate(output);
    result.set(sums);
    return result;
});
