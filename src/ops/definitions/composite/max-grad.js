// reduceMaxGrad: the gradient of reduceMax (x reduced to y, its gradient g), as one op, so that a
// kernel can give each group of x its share in one pass: the elements that are the largest share
// the group's gradient, the others get 0. Max pooling's gradient is one, over all of a layer's
// images. Its decomposition is the rule that reduceMax's gradient was before.

import { formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { reducedShape } from "../reduce.js";
import { keepReduced } from "../rules.js";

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
    "dtype": ([, , g]) => g,
    // The result and the gradient are broadcast over x by the element-wise ops, not copied to its
    // shape first; elements that tie for the largest share the gradient.
    "decompose": (ops, [x, y, g], attrs) => {
        const keep = (value) => keepReduced(ops, value, x, attrs);
        const largest = ops.sub(1, ops.cast(ops.greater(keep(y), x), g.dtype));
        const ties = ops.reduceSum(largest, attrs.axes, true);
        return ops.div(ops.mul(keep(g), largest), ties);
    }
});
