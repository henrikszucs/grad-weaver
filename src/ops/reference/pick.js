// Reference kernels of indexSelect and indexAdd (ops/definitions/pick.js): the loops of util.js
// that gather and scatterAdd share. A value is seen as [outer, along, inner]: the dimensions
// before the axis, the axis, and those after it. An index that names no slice picks zeros
// (indexSelect) and adds nothing (indexAdd).

import { allocate, defineReferenceKernel } from "./registry.js";
import { addSlices, around, pickSlices } from "./util.js";

defineReferenceKernel("indexSelect", ([x, indices], { axis }, output) => pickSlices(x, indices, around(x.shape, axis), allocate(output)));

defineReferenceKernel("indexAdd", ([values, indices], { axis, size }, output) => addSlices(values, indices, around(values.shape, axis), size, output));
