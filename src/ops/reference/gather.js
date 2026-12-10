// Reference kernels of gather and scatterAdd (ops/definitions/gather.js): indexSelect's and
// indexAdd's loops (util.js) on a table seen as [1, rows, width]. An index that names no row picks
// zeros (gather) and adds nothing (scatterAdd).

import { sizeOf } from "../../core/graph/shape.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { addSlices, pickSlices } from "./util.js";

defineReferenceKernel("gather", ([x, indices], attrs, output) => pickSlices(x, indices, [1, x.shape[0], sizeOf(x.shape.slice(1))], allocate(output)));

// Summed in double precision in the order of the indices, then rounded once when stored.
defineReferenceKernel("scatterAdd", ([indices, values], { rows }, output) => {
    const width = sizeOf(values.shape.slice(indices.shape.length));
    return addSlices(values, indices, [1, indices.data.length, width], rows, output);
});
