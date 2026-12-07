// Reference kernel of cumulativeSum (ops/definitions/scan.js): each row along the axis is walked
// in order, from its end if reversed, its running sum kept in double precision and rounded once
// as each element is stored, as reduceSum's sums are; 32-bit integers wrap as they go.

import { allocate, defineReferenceKernel } from "./registry.js";
import { around, wrapsAt32Bits } from "./util.js";

defineReferenceKernel("cumulativeSum", ([x], { axis, exclusive, reverse }, output) => {
    const [outer, length, inner] = around(x.shape, axis);
    const wraps = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    const step = reverse ? -inner : inner;
    for (let o = 0; o < outer; o++) {
        for (let k = 0; k < inner; k++) {
            let at = o * length * inner + k + (reverse ? (length - 1) * inner : 0);
            let sum = 0;
            for (let j = 0; j < length; j++, at += step) {
                if (exclusive) {
                    result[at] = sum;
                }
                sum = wraps ? (sum + x.data[at]) | 0 : sum + x.data[at];
                if (!exclusive) {
                    result[at] = sum;
                }
            }
        }
    }
    return result;
});
