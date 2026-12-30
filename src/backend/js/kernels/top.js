// The "js" kernel of argTopK (ops/definitions/composite/sort.js), a composite op whose decomposition
// is argSort's first k positions: each row's k best by core/order.js, a binary heap of the k best
// where k is small beside the row (a pass over it, where argSort's reference sorts the whole row
// with a comparison function), else the row's whole order. Its positions are the decomposition's,
// for every dtype: its order is argSort's. "wasm" inherits it; topK, made of argTopK and
// takeAlong, runs on it too.

import { topOf } from "../../../core/order.js";
import "../../../ops/definitions/index.js";
import { around } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";

registerKernel({
    "op": "argTopK",
    "backend": "js",
    "name": "js.argTopK.heap",
    "cost": () => 0.25,
    "create": (node) => ({
        "run": ([x], output) => {
            const { k, axis, largest } = node.attrs;
            const [outer, length, inner] = around(x.shape, axis);
            const result = output.data;
            for (let o = 0; o < outer; o++) {
                for (let i = 0; i < inner; i++) {
                    const best = topOf(x.data, o * length * inner + i, length, k, largest, inner);
                    for (let j = 0; j < k; j++) {
                        result[(o * k + j) * inner + i] = best[j];
                    }
                }
            }
            return result;
        }
    })
});
