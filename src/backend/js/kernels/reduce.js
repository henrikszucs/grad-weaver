// "js" kernels of the reductions reduceSum, reduceMean and reduceMax, with the reference's
// arithmetic (ops/reference/reduce.js): each result element combines its elements of x in the
// order they are in x, in doubles, sums of 32-bit integers wrapping as they go. The reference
// first maps every element of x to its result element; these walk x a row at a time instead
// (groups.js). The results are bit for bit the reference's.

import { getDType } from "../../../core/dtype/index.js";
import "../../../ops/definitions/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { forEachRow, groupsOf } from "./groups.js";

// A reduction kernel: combine(x, shape, groups, dtype) returns the result elements as doubles.
function reductionKernel(op, combine) {
    registerKernel({
        op,
        "backend": "js",
        "name": `js.${op}.rows`,
        "cost": () => 0.25,
        "create": (node) => ({
            "run": ([x], output) => {
                output.data.set(combine(x.data, x.shape, groupsOf(x.shape, node.attrs.axes), output.dtype));
                return output.data;
            }
        })
    });
}

// The sum of each group, in doubles, or wrapping at 32 bits where the result's dtype does.
function sums(x, shape, groups, dtype) {
    const result = new Float64Array(groups.count);
    const { at, step } = groups.index;
    if (wrapsAt32Bits(dtype)) {
        forEachRow(shape, (start, end) => {
            for (let i = start, g = at(start); i < end; i++, g += step) {
                result[g] = (result[g] + x[i]) | 0;
            }
        });
    } else {
        forEachRow(shape, (start, end) => {
            for (let i = start, g = at(start); i < end; i++, g += step) {
                result[g] += x[i];
            }
        });
    }
    return result;
}

reductionKernel("reduceSum", sums);

// The sum of each group, in doubles, divided by the group's size.
reductionKernel("reduceMean", (x, shape, groups) => {
    const result = sums(x, shape, groups, "float64");
    for (let g = 0; g < result.length; g++) {
        result[g] /= groups.size;
    }
    return result;
});

// The largest element of each group (Math.max: NaN wins, and +0 is larger than -0), starting
// from the dtype's smallest value, which is also the result of a group of none.
reductionKernel("reduceMax", (x, shape, groups, dtype) => {
    const { kind, bits, signed } = getDType(dtype);
    const smallest = kind === "float" ? -Infinity : (kind === "int" && signed ? -(2 ** (bits - 1)) : 0);
    const result = new Float64Array(groups.count).fill(smallest);
    const { at, step } = groups.index;
    forEachRow(shape, (start, end) => {
        for (let i = start, g = at(start); i < end; i++, g += step) {
            result[g] = Math.max(result[g], x[i]);
        }
    });
    return result;
});
