// The built-in rewrite rules (see core/compiler/rewrite.js): the ops of a Dense or a Conv2D
// layer as one op, `dense` or `conv2dBias` (ops/definitions/composite/layer-ops.js), where a
// backend has a kernel for it. The kernel adds the bias and applies the activation as it stores
// the product, which saves a pass over the result and the memory of the values in between. And
// a matrix product of transposes as one op, `matmulTransposed`, whose kernel reads them as they
// are, without the copies that transpose makes. And a product of a quantized weight as one op,
// `dequantizedDense` or `dequantizedMatmul`, whose kernel reads the codes and their scale.
//
// In a training step this needs relu's gradient to use its result, not its input (see relu in
// ops/definitions/elementwise.js): otherwise the backward pass would use the value before the
// activation, and the pattern could not be replaced.

import { registerRewrite } from "../core/compiler/rewrite.js";
import "./definitions/index.js";
import { getDType } from "../core/dtype/index.js";
import { sameShape } from "../core/graph/shape.js";
import { transposeAxes } from "./definitions/shape.js";

/**
 * A layer's ops, read backwards from `instruction`: [relu <-] add <- product (matmul or conv2d),
 * where the add takes the product and a bias of one value per unit, in either order.
 */
function layerPattern(product, activation) {
    return (instruction, view) => {
        let add = instruction;
        if (activation === "relu") {
            if (instruction.op !== "relu") {
                return null;
            }
            add = view.producer(instruction.inputs[0]);
        }
        if (add?.op !== "add") {
            return null;
        }
        for (const [productInput, biasInput] of [[0, 1], [1, 0]]) {
            const made = view.producer(add.inputs[productInput]);
            // dense takes one matrix as its kernel, not a batch of them.
            if (made?.op !== product || (product === "matmul" && view.values[made.inputs[1]].shape.length !== 2)) {
                continue;
            }
            const bias = view.values[add.inputs[biasInput]].shape;
            if (bias.length !== 1 || bias[0] !== view.values[made.output].shape.at(-1)) {
                continue;
            }
            return {
                "nodes": activation === "relu" ? [made, add, instruction] : [made, add],
                "inputs": [...made.inputs, add.inputs[biasInput]],
                "attrs": { ...made.attrs, activation }
            };
        }
        return null;
    };
}

// The rules with the activation go first, so that a layer with relu becomes one op, not an op
// and a relu.
registerRewrite({ "name": "dense-relu", "replacement": "dense", "priority": 1, "match": layerPattern("matmul", "relu") });
registerRewrite({ "name": "dense", "replacement": "dense", "match": layerPattern("matmul", "linear") });
registerRewrite({ "name": "conv2d-bias-relu", "replacement": "conv2dBias", "priority": 1, "match": layerPattern("conv2d", "relu") });
registerRewrite({ "name": "conv2d-bias", "replacement": "conv2dBias", "match": layerPattern("conv2d", "linear") });

// matmul <- transpose of either input, or both (the gradients of a Dense layer, attention's heads).
// Only the matmul is replaced: it reads the transposes' inputs, and a transpose that nothing else
// reads then goes (see rewriteProgram()), also one that two products read.
registerRewrite({
    "name": "matmul-transposed",
    "replacement": "matmulTransposed",
    "match": (instruction, view) => {
        if (instruction.op !== "matmul") {
            return null;
        }
        const transposes = instruction.inputs.map((input) => {
            const made = view.producer(input);
            return made?.op === "transpose" ? made : null;
        });
        if (transposes.every((made) => made === null)) {
            return null;
        }
        const axesOf = (made) => (made === null ? null : transposeAxes(made.attrs.axes, view.values[made.inputs[0]].shape.length));
        return {
            "nodes": [instruction],
            "inputs": instruction.inputs.map((input, position) => transposes[position]?.inputs[0] ?? input),
            "attrs": { "axesA": axesOf(transposes[0]), "axesB": axesOf(transposes[1]), "accumulate": instruction.attrs.accumulate }
        };
    }
});

// A product of a quantized weight (ops/definitions/composite/dequantized.js): a Dense layer's ops,
// or a matmul, whose kernel is a matrix of integer codes times a scale, as dequantize's
// decomposition makes it (the program holds that, dequantize having no kernel): mul(cast(codes),
// scale), the cast to the scale's dtype. Only the product is replaced, as with the transposes
// above: it reads the codes and the scale, and a cast and mul that nothing else reads then go.
// Tried before the rules without it.
const dequantizedOf = (index, view) => {
    const made = view.producer(index);
    if (made?.op !== "mul" || view.values[index].shape.length !== 2) {
        return null;
    }
    const cast = view.producer(made.inputs[0]);
    const codes = cast?.op === "cast" ? view.values[cast.inputs[0]] : null;
    const scaleValue = view.values[made.inputs[1]];
    // dequantize takes a float scale: integer arithmetic on codes is no dequantize.
    if (codes === null || getDType(codes.dtype).kind !== "int" || getDType(scaleValue.dtype).kind !== "float"
        || view.values[cast.output].dtype !== scaleValue.dtype || !sameShape(codes.shape, view.values[index].shape)) {
        return null;
    }
    return { "inputs": [cast.inputs[0], made.inputs[1]] };
};
for (const activation of ["relu", "linear"]) {
    const layer = layerPattern("matmul", activation);
    registerRewrite({
        "name": activation === "relu" ? "dequantized-dense-relu" : "dequantized-dense",
        "replacement": "dequantizedDense",
        "priority": activation === "relu" ? 3 : 2,
        "match": (instruction, view) => {
            const found = layer(instruction, view);
            const dequantized = found && dequantizedOf(found.inputs[1], view);
            return dequantized && { ...found, "inputs": [found.inputs[0], ...dequantized.inputs, found.inputs[2]] };
        }
    });
}
registerRewrite({
    "name": "dequantized-matmul",
    "replacement": "dequantizedMatmul",
    "priority": 2,
    "match": (instruction, view) => {
        const dequantized = instruction.op === "matmul" ? dequantizedOf(instruction.inputs[1], view) : null;
        return dequantized && { "nodes": [instruction], "inputs": [instruction.inputs[0], ...dequantized.inputs], "attrs": instruction.attrs };
    }
});
