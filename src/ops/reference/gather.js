// Reference kernels of gather and scatterAdd (ops/definitions/gather.js). An index that names no
// row picks zeros (gather) and adds nothing (scatterAdd).

import { sizeOf } from "../../core/graph/shape.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { wrapsAt32Bits } from "./util.js";

defineReferenceKernel("gather", ([x, indices], attrs, output) => {
    const rows = x.shape[0];
    const width = sizeOf(x.shape.slice(1));
    const result = allocate(output);
    for (let i = 0; i < indices.data.length; i++) {
        const row = indices.data[i];
        if (row >= 0 && row < rows) {
            for (let j = 0; j < width; j++) {
                result[i * width + j] = x.data[row * width + j];
            }
        } else {
            result.fill(0, i * width, (i + 1) * width);
        }
    }
    return result;
});

// Summed in double precision in the order of the indices, then rounded once when stored.
defineReferenceKernel("scatterAdd", ([indices, values], { rows }, output) => {
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const sums = new Float64Array(rows * width);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let i = 0; i < indices.data.length; i++) {
        const row = indices.data[i];
        if (!(row >= 0 && row < rows)) {
            continue;
        }
        for (let j = 0; j < width; j++) {
            const at = row * width + j;
            sums[at] = wrapped ? (sums[at] + values.data[i * width + j]) | 0 : sums[at] + values.data[i * width + j];
        }
    }
    const result = allocate(output);
    result.set(sums);
    return result;
});
