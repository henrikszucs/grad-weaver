// "js" kernels of the composite ops softmax and logSoftmax (ops/definitions/composite/softmax.js),
// one row along the axis at a time, doing their decompositions' arithmetic (see composite.js).
// sigmoid, the third op of that file, is element-wise: it has code in backend/js/expressions.js
// instead.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { compositeKernel } from "./composite.js";

// softmax and logSoftmax, one row along the axis at a time. Softmax: exp(x - largest), divided by
// the sum. Log-softmax: (x - largest) minus the log of the sum of their exps.
function alongRows(log) {
    return ([x], output, { axis }, round) => {
        const along = normalizeAxis(axis, x.shape.length);
        const length = x.shape[along];
        const inner = sizeOf(x.shape.slice(along + 1));
        const outer = sizeOf(x.shape.slice(0, along));
        const values = x.data;
        const result = output.data;
        for (let o = 0; o < outer; o++) {
            for (let j = 0; j < inner; j++) {
                const base = o * length * inner + j;
                // Math.max, as reduceMax: NaN wins, and +0 beats -0.
                let largest = -Infinity;
                for (let k = 0; k < length; k++) {
                    largest = Math.max(largest, values[base + k * inner]);
                }
                let sum = 0;
                for (let k = 0; k < length; k++) {
                    const at = base + k * inner;
                    const shifted = round(values[at] - largest);
                    const exp = round(Math.exp(shifted));
                    // Kept in the result for the last pass: what the decomposition keeps there.
                    result[at] = log ? shifted : exp;
                    sum += exp;
                }
                const total = round(sum);
                const logTotal = round(Math.log(total));
                for (let k = 0; k < length; k++) {
                    const at = base + k * inner;
                    result[at] = log ? round(result[at] - logTotal) : round(result[at] / total);
                }
            }
        }
        return result;
    };
}

compositeKernel("softmax", "js.softmax.rows", alongRows(false));
compositeKernel("logSoftmax", "js.logSoftmax.rows", alongRows(true));
