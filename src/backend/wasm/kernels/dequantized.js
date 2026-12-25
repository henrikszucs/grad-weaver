// "wasm" kernels of the products of a quantized weight (dequantizedMatmul, dequantizedDense:
// ops/definitions/composite/dequantized.js): the weight made in scratch memory of the kernel's, in
// the device's memory, as dequantize's decomposition makes it (each code cast to the result's
// dtype, then times its scale, each rounded: weightInto() of the "js" kernels), then the product
// as the SIMD kernels of matmul and dense compute it (products.js). Without them a product of a
// quantized weight would run the "js" kernels, which "wasm" inherits.

import "../../../ops/definitions/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { broadcastMap } from "../../../ops/reference/util.js";
import { weightInto } from "../../js/kernels/dequantized.js";
import { create as productOf } from "./products.js";
import { registerWasmKernel, sameDType, SIZES } from "./register.js";

// The node of the product that follows: the weight in the codes' place, in the result's dtype.
function productNode(node) {
    const [x, codes, , bias] = node.inputs;
    const weight = { ...codes, "dtype": node.output.dtype };
    const dense = node.op === "dequantizedDense";
    return { ...node, "op": dense ? "dense" : "matmul", "inputs": dense ? [x, weight, bias] : [x, weight] };
}

function create(node, device) {
    const { dtype } = node.output;
    const product = productOf(productNode(node), device);
    const count = sizeOf(node.inputs[1].shape);
    const map = broadcastMap(node.inputs[2].shape, node.inputs[1].shape);
    return {
        "scratch": Math.ceil((count * SIZES[dtype]) / 16) * 16,
        "run": (inputs, output, scratch) => {
            const [x, codes, scale, bias] = inputs;
            // A view of the scratch memory, made again each time: the memory may have grown.
            // A weight of no elements asked for no memory, and got none.
            const Values = dtype === "float64" ? Float64Array : Float32Array;
            const weight = { "data": count === 0 ? new Values(0) : new Values(scratch.buffer, scratch.byteOffset, count), "shape": codes.shape };
            weightInto(codes, scale, weight.data, dtype, map);
            return product.run(bias === undefined ? [x, weight] : [x, weight, bias], output);
        }
    };
}

// float32 or float64 throughout, but the codes, which are integers.
const supports = (node) => sameDType({ ...node, "inputs": node.inputs.filter((_, index) => index !== 1) });

for (const op of ["dequantizedMatmul", "dequantizedDense"]) {
    registerWasmKernel(op, "simd", { supports, create });
}
