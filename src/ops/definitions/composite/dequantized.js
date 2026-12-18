// Products of a quantized weight, composite (see index.js): matmul and dense of the values that
// integer codes and their scale stand for, as one op, whose kernel scales each code as it loads
// it, so that the weight is never written out in floats (on "webgpu", "vulkan" and "cuda", the codes
// are read packed, as the device holds them: backend/gpu/packed.js). A quantized model's graph reads a
// weight as a dequantize of its codes (model/quantize.js); rewrite rules (ops/rewrites.js) put
// these where a backend has a kernel for them, so saved models never hold them.

import { getDType } from "../../../core/dtype/index.js";
import { formatShape } from "../../../core/graph/shape.js";
import { defineOp, getOp } from "../../registry.js";
import { ACCUMULATE } from "../linalg.js";

// The weight's shape and dtype, by dequantize's rules: a matrix, as a layer's kernel is.
function weightShape(codes, scale, name) {
    if (codes.length !== 2) {
        throw new RangeError(`${name} takes codes of a matrix, [inner, columns], but got ${formatShape(codes)}.`);
    }
    return getOp("dequantize").shape([codes, scale], {});
}
const weightDType = (codes, scale) => getOp("dequantize").dtype([codes, scale], {});

// Kernels take integer codes, and every other input of the result's dtype.
const kernelInputs = ([first, codes, ...others], output) => getDType(codes).kind === "int" && [first, ...others].every((dtype) => dtype === output);

// matmul(a, dequantize(codes, scale)).
defineOp({
    "name": "dequantizedMatmul",
    "inputs": ["a", "codes", "scale"],
    "attrs": { ...ACCUMULATE },
    "args": ["accumulate"],
    "shape": ([a, codes, scale], attrs) => getOp("matmul").shape([a, weightShape(codes, scale, "dequantizedMatmul")], attrs),
    "dtype": ([a, codes, scale], attrs) => getOp("matmul").dtype([a, weightDType(codes, scale)], attrs),
    "decompose": (ops, [a, codes, scale], { accumulate }) => ops.matmul(a, ops.dequantize(codes, scale), accumulate),
    kernelInputs
});

// dense(x, dequantize(codes, scale), bias, activation): a Dense layer of a quantized kernel.
defineOp({
    "name": "dequantizedDense",
    "inputs": ["x", "codes", "scale", "bias"],
    "attrs": { "activation": { "type": "string", "default": "linear" }, ...ACCUMULATE },
    "args": ["activation", "accumulate"],
    "shape": ([x, codes, scale, bias], attrs) => getOp("dense").shape([x, weightShape(codes, scale, "dequantizedDense"), bias], attrs),
    "dtype": ([x, codes, scale, bias], attrs) => getOp("dense").dtype([x, weightDType(codes, scale), bias], attrs),
    "decompose": (ops, [x, codes, scale, bias], { activation, accumulate }) => ops.dense(x, ops.dequantize(codes, scale), bias, activation, accumulate),
    kernelInputs
});
