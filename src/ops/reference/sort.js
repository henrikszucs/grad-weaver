// The reference kernel of argSort (ops/definitions/sort.js): each row along the axis, a value seen
// as [outer, along, inner] as util.js's loops see it, sorted stably in argMax's order: NaN above
// every number, -0 and +0 equal, and elements that tie in the order of their positions.

import { allocate, defineReferenceKernel } from "./registry.js";
import { around } from "./util.js";

// -1, 0 or 1 as a comes before, with or after b from the smallest: NaN is the largest.
function compare(a, b) {
    if (a !== a) {
        return b !== b ? 0 : 1;
    }
    if (b !== b) {
        return -1;
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

defineReferenceKernel("argSort", ([x], { axis, descending }, output) => {
    const [outer, length, inner] = around(x.shape, axis);
    const result = allocate(output);
    const sign = descending ? -1 : 1;
    const order = new Array(length);
    for (let o = 0; o < outer; o++) {
        for (let k = 0; k < inner; k++) {
            const first = o * length * inner + k;
            for (let j = 0; j < length; j++) {
                order[j] = j;
            }
            // Array's sort is stable, and so are ties of equal values here: by position.
            order.sort((a, b) => sign * compare(x.data[first + a * inner], x.data[first + b * inner]) || a - b);
            for (let j = 0; j < length; j++) {
                result[first + j * inner] = order[j];
            }
        }
    }
    return result;
});
