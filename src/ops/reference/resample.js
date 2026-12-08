// Reference kernel of resample (ops/definitions/resample.js): each result element is the sum of
// its taps (definitions/resample-taps.js), weight times input, in doubles from +0 in the table's
// order, rounded once as it is stored; nearest copies its input element instead, and its
// transpose adds as reduceSum does (32-bit integers wrap).

import { methodOf, tapsOfNode } from "../definitions/resample-taps.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { around, wrapsAt32Bits } from "./util.js";

defineReferenceKernel("resample", ([x], attrs, output) => {
    const [outer, length, inner] = around(x.shape, attrs.axis);
    const { count, taps, indices, weights } = tapsOfNode(x.shape, attrs, output.dtype);
    const result = allocate(output);
    const nearest = methodOf(attrs.method) === "nearest";
    const wraps = wrapsAt32Bits(output.dtype);
    for (let o = 0; o < outer; o++) {
        for (let r = 0; r < count; r++) {
            const at = (o * count + r) * inner;
            for (let k = 0; k < inner; k++) {
                const first = o * length * inner + k;
                if (nearest && !attrs.transposed) {
                    result[at + k] = x.data[first + indices[r * taps] * inner];
                    continue;
                }
                let sum = 0;
                for (let t = r * taps; t < (r + 1) * taps && indices[t] >= 0; t++) {
                    const value = x.data[first + indices[t] * inner];
                    if (nearest) {
                        sum = wraps ? (sum + value) | 0 : sum + value;
                    } else {
                        sum += weights[t] * value;
                    }
                }
                result[at + k] = sum;
            }
        }
    }
    return result;
});
