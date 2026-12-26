// Reference kernels of indexSelect, indexAdd and indexMax (ops/definitions/pick.js): the loops of
// util.js that gather and scatterAdd share, and the largest kept in place of the sum. A value is
// seen as [outer, along, inner]: the dimensions before the axis, the axis, and those after it. An
// index that names no slice picks zeros (indexSelect) and adds nothing (indexAdd, indexMax).

import { allocate, defineReferenceKernel } from "./registry.js";
import { addSlices, around, pickSlices, smallestOf } from "./util.js";

defineReferenceKernel("indexSelect", ([x, indices], { axis }, output) => pickSlices(x, indices, around(x.shape, axis), allocate(output)));

defineReferenceKernel("indexAdd", ([values, indices], { axis, size }, output) => addSlices(values, indices, around(values.shape, axis), size, output));

// Each slice starts from the dtype's smallest value, as reduceMax's groups do, and keeps it where
// no index names it. Math.max: NaN wins, and +0 is larger than -0.
defineReferenceKernel("indexMax", ([values, indices], { axis, size }, output) => {
    const [outer, count, inner] = around(values.shape, axis);
    const largest = new Float64Array(outer * size * inner).fill(smallestOf(output.dtype));
    for (let o = 0; o < outer; o++) {
        for (let j = 0; j < count; j++) {
            const index = indices.data[j];
            if (!(index >= 0 && index < size)) {
                continue;
            }
            const from = (o * count + j) * inner;
            const to = (o * size + index) * inner;
            for (let k = 0; k < inner; k++) {
                largest[to + k] = Math.max(largest[to + k], values.data[from + k]);
            }
        }
    }
    const result = allocate(output);
    result.set(largest);
    return result;
});
