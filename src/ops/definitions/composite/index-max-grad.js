// indexMaxGrad: the gradient of indexMax (values taken to y by their indices along an axis, g its
// gradient), as one op, as reduceMaxGrad is (max-grad.js), so that a kernel can give each value its
// share in one pass: the values that are their slice's largest share the slice's gradient (all of
// a slice's values where its largest is NaN), the others get 0, and so does a value whose index
// names no slice. A share of a gradient is a real number: the result has the gradient's dtype if
// that is a float, and is float32 for a gradient of integers or bools.

import { formatShape, normalizeAxis, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { inDType, ownAxis, real, requireIndices } from "../rules.js";

defineOp({
    "name": "indexMaxGrad",
    "inputs": ["values", "indices", "y", "g"],
    "attrs": { "axis": { "type": "int" } },
    "args": ["axis"],
    "shape": ([values, indices, y, g], { axis }) => {
        const along = ownAxis(values, axis, "indexMaxGrad", "pick along");
        if (indices.length !== 1 || indices[0] !== values[along]) {
            throw new RangeError(`indexMaxGrad needs an index per slice of values along axis ${axis}: ${formatShape(values)} has ${values[along]}, the indices are ${formatShape(indices)}.`);
        }
        for (const [name, shape] of [["y", y], ["g", g]]) {
            if (shape.length !== values.length || shape.some((size, each) => each !== along && size !== values[each])) {
                throw new RangeError(`indexMaxGrad: ${name} must have the shape of values but along axis ${axis}, as indexMax gives it, but ${formatShape(shape)} does not fit ${formatShape(values)}.`);
            }
        }
        if (!sameShape(y, g)) {
            throw new RangeError(`indexMaxGrad: y and g must have one shape, but have ${formatShape(y)} and ${formatShape(g)}.`);
        }
        return values;
    },
    "dtype": ([, indices, , g]) => {
        requireIndices(indices, "indexMaxGrad");
        return real(g);
    },
    // Each value's slice's largest and gradient picked to it (0 where its index names none), and
    // the count of the values that tie for the largest added up per slice and picked back: at least
    // 1 where the index names a slice, which holds its largest; 0 where it names none, whose share
    // is then 0 / 1.
    "decompose": (ops, [values, indices, y, g], { axis }) => {
        const dtype = real(g.dtype);
        const size = y.shape[normalizeAxis(axis, y.shape.length)];
        const largest = ops.sub(1, ops.cast(ops.greater(ops.indexSelect(y, indices, axis), values), dtype));
        const ties = ops.indexSelect(ops.indexAdd(largest, indices, axis, size), indices, axis);
        const shares = ops.div(ops.mul(ops.indexSelect(g, indices, axis), largest), ops.maximum(ties, 1));
        // Next to a packed float the 1 is float32 (see the op builder), and so are the shares,
        // which are then rounded to the op's dtype once.
        return inDType(ops, shares, dtype);
    }
});
