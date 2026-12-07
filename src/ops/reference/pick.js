// Reference kernels of indexSelect and indexAdd (ops/definitions/pick.js). A value is seen as
// [outer, along, inner]: the dimensions before the axis, the axis, and those after it. An index
// that names no slice picks zeros (indexSelect) and adds nothing (indexAdd).

import { normalizeAxis, sizeOf } from "../../core/graph/shape.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { wrapsAt32Bits } from "./util.js";

// The sizes of [outer, along, inner] of a shape around an axis.
function around(shape, axis) {
    const along = normalizeAxis(axis, shape.length);
    return [sizeOf(shape.slice(0, along)), shape[along], sizeOf(shape.slice(along + 1))];
}

defineReferenceKernel("indexSelect", ([x, indices], { axis }, output) => {
    const [outer, length, inner] = around(x.shape, axis);
    const count = indices.data.length;
    const result = allocate(output);
    for (let o = 0; o < outer; o++) {
        for (let j = 0; j < count; j++) {
            const index = indices.data[j];
            const to = (o * count + j) * inner;
            if (index >= 0 && index < length) {
                const from = (o * length + index) * inner;
                for (let k = 0; k < inner; k++) {
                    result[to + k] = x.data[from + k];
                }
            } else {
                result.fill(0, to, to + inner);
            }
        }
    }
    return result;
});

// Summed in double precision in the order of the indices, then rounded once when stored, as
// scatterAdd's sums are.
defineReferenceKernel("indexAdd", ([values, indices], { axis, size }, output) => {
    const [outer, count, inner] = around(values.shape, axis);
    const sums = new Float64Array(outer * size * inner);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let o = 0; o < outer; o++) {
        for (let j = 0; j < count; j++) {
            const index = indices.data[j];
            if (!(index >= 0 && index < size)) {
                continue;
            }
            const from = (o * count + j) * inner;
            const to = (o * size + index) * inner;
            for (let k = 0; k < inner; k++) {
                const sum = sums[to + k] + values.data[from + k];
                sums[to + k] = wrapped ? sum | 0 : sum;
            }
        }
    }
    const result = allocate(output);
    result.set(sums);
    return result;
});
