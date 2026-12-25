// maxPoolGrad: the gradient of maxPool (x pooled to y, its gradient g) as one op, so that a GPU
// kernel can make it in a pass or two over x where its decomposition is copies of x's windows,
// reduceMaxGrad and the windows' gradients (slices, pads and sums), as many dispatches. Its
// decomposition is exactly what autodiff made of maxPool's before it had this op (maxPool's
// decomposition, emitted again and differentiated: decompositionGradients()), so its values are
// those, bit for bit on the CPU: the elements of a window that no other is above share its
// gradient (ties, and NaN, share; a padded position too where nothing inside is above it).

import { decompositionGradients } from "../../../core/compiler/autodiff.js";
import { getDType } from "../../../core/dtype/index.js";
import { formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp, getOp } from "../../registry.js";
import { real } from "../rules.js";
// maxPool, which this reads, registered first.
import "./pool.js";

defineOp({
    "name": "maxPoolGrad",
    "inputs": ["x", "y", "g"],
    "attrs": getOp("maxPool").attrs,
    "args": ["window", "strides", "padding", "pads", "ceilMode"],
    "shape": ([x, y, g], attrs, graph) => {
        const pooled = getOp("maxPool").shape([x], attrs, graph);
        for (const [name, shape] of [["y", y], ["g", g]]) {
            if (!sameShape(shape, pooled)) {
                throw new RangeError(`maxPoolGrad: ${name} must have the shape of x pooled, ${formatShape(pooled)}, but has ${formatShape(shape)}.`);
            }
        }
        return x;
    },
    // A share of a gradient is a real number, and a packed dtype's gradient is kept in the native
    // float it widens to, as autodiff keeps it (gradientDType() there).
    // A gradient flows through floats only: of integers or bools there is none to take.
    "dtype": ([x, , g]) => {
        if (getDType(x).kind !== "float") {
            throw new TypeError(`maxPoolGrad: x must be of a float dtype, as a gradient flows through floats alone, but is ${x}.`);
        }
        const dtype = getDType(real(g));
        return dtype.packed ? dtype.widen : dtype.name;
    },
    "decompose": (ops, [x, y, g], attrs) => {
        const node = { "op": "maxPool", "version": undefined, "inputs": [x], attrs };
        const [gradient] = decompositionGradients(x.graph, ops, node, [g], new Set([x]));
        // In g's dtype, as the rule says, where x's gradient is kept in another.
        const wanted = getDType(real(g.dtype)).packed ? getDType(real(g.dtype)).widen : getDType(real(g.dtype)).name;
        return gradient.dtype === wanted ? gradient : ops.cast(gradient, wanted);
    }
});
