// reduceMaxGrad: the gradient of reduceMax (x reduced to y, its gradient g), as one op, so that a
// kernel can give each group of x its share in one pass: the elements that are the largest share
// the group's gradient, the others get 0. Max pooling's gradient is one, over all of a layer's
// images. Its decomposition is the rule that reduceMax's gradient was before. A share of a
// gradient is a real number: the result has the gradient's dtype if that is a float, and is
// float32 for a gradient of integers or bools.

import { formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { reducedShape } from "../reduce.js";
import { keepReduced, real } from "../rules.js";

defineOp({
    "name": "reduceMaxGrad",
    "inputs": ["x", "y", "g"],
    "attrs": { "axes": { "type": "ints", "default": null }, "keepDims": { "type": "bool", "default": false } },
    "args": ["axes", "keepDims"],
    "shape": ([x, y, g], attrs) => {
        const reduced = reducedShape([x], attrs);
        for (const [name, shape] of [["y", y], ["g", g]]) {
            if (!sameShape(shape, reduced)) {
                throw new RangeError(`reduceMaxGrad: ${name} must have the shape of x reduced, ${formatShape(reduced)}, but has ${formatShape(shape)}.`);
            }
        }
        return x;
    },
    "dtype": ([, , g]) => real(g),
    // The result and the gradient are broadcast over x by the element-wise ops, not copied to its
    // shape first; elements that tie for the largest share the gradient.
    "decompose": (ops, [x, y, g], attrs) => {
        const keep = (value) => keepReduced(ops, value, x, attrs);
        const dtype = real(g.dtype);
        const largest = ops.sub(1, ops.cast(ops.greater(keep(y), x), dtype));
        const ties = ops.reduceSum(largest, attrs.axes, true);
        const shares = ops.div(ops.mul(keep(g), largest), ties);
        // Next to a packed float the 1 is float32 (see the op builder), and so are the shares,
        // which are then rounded to the op's dtype once.
        return shares.dtype === dtype ? shares : ops.cast(shares, dtype);
    }
});
