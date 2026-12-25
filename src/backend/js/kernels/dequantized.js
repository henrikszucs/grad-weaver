// "js" kernels of the products of a quantized weight (dequantizedMatmul, dequantizedDense:
// ops/definitions/composite/dequantized.js): their decompositions' arithmetic, the codes made into
// the weight as dequantize's decomposition makes it (each code cast to the result's dtype, then
// times its scale, each rounded), in scratch memory of the kernel's, then the product as js.matmul.rows
// and js.dense.rows compute it. They are what a GPU step runs on the host; "wasm" has its own (its
// dequantized.js), and on WebGPU the kernels scale codes as they load them.

import "../../../ops/definitions/index.js";
import { getDType } from "../../../core/dtype/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { broadcastMap } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { FLOAT_DTYPES, roundingOf } from "./dtypes.js";
import { denseInto, matmulInto } from "./matmul.js";

/**
 * Writes into `data` the weight that codes and a scale stand for, rounded to `dtype` as dequantize
 * rounds it. `map` is broadcastMap() of the scale's shape to the codes', which a kernel makes once.
 */
export function weightInto(codes, scale, data, dtype, map = broadcastMap(scale.shape, codes.shape)) {
    const round = roundingOf(dtype);
    for (let index = 0; index < data.length; index++) {
        data[index] = round(round(codes.data[index]) * scale.data[map === null ? index : map[index]]);
    }
    return data;
}

for (const op of ["dequantizedMatmul", "dequantizedDense"]) {
    registerKernel({
        op,
        "backend": "js",
        "name": `js.${op}.rows`,
        "dtypes": FLOAT_DTYPES,
        "cost": () => 0.25,
        "create": (node, device) => {
            const { dtype } = node.output;
            const count = sizeOf(node.inputs[1].shape);
            const Values = getDType(dtype).array;
            const map = broadcastMap(node.inputs[2].shape, node.inputs[1].shape);
            return {
                // The weight's memory, which the plan gives: shared with the device's threads.
                "scratch": count * Values.BYTES_PER_ELEMENT,
                "run": ([x, codes, scale, bias], output, scratch) => {
                    // A weight of no elements asked for no memory, and got none.
                    const weight = { "data": count === 0 ? new Values(0) : new Values(scratch.buffer, scratch.byteOffset, count), "shape": codes.shape, dtype };
                    weightInto(codes, scale, weight.data, dtype, map);
                    return op === "dequantizedDense" ? denseInto(x, weight, bias, output, node.attrs, device) : matmulInto(x, weight, output, node.attrs, device);
                }
            };
        }
    });
}
