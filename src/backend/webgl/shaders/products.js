// The matrix product on WebGL: each pixel computes one result element, a sum over a loop of
// constant length, in the type its dtype is calculated in, rounded to the dtype once
// (glsl/values.js); and the sum of products that the convolutions share (productSum()). WebGL has no shared memory, so there are no tiles;
// the GPU's texture cache serves the rows and columns that neighbouring pixels share. A Dense
// layer as one op (dense, ops/rewrites.js) is the product with its bias and activation, and a
// product of transposes (matmulTransposed, likewise) reads its inputs through the transposes.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { Glsl, inputsOf, offset, reluOf, round, widen, ZERO } from "../glsl/index.js";

/**
 * The operands of a product node (matmul, dense, matmulTransposed) as it reads them: for each,
 * its shape as read and the steps in its input of each of that shape's dimensions (null where it
 * is read as it is; matmulTransposed's axesA and axesB, a transpose's axes), and productLayout()
 * of the shapes as read: { readA, readB, count, rows, inner, columns, batched }.
 */
export function productOperands(node) {
    const [a, b] = node.inputs;
    const readOf = (input, axes) => {
        if (axes === undefined || axes === null) {
            return { "shape": input.shape, "steps": null };
        }
        const order = transposeAxes(axes, input.shape.length);
        const strides = stridesOf(input.shape);
        return { "shape": order.map((axis) => input.shape[axis]), "steps": order.map((axis) => strides[axis]) };
    };
    const [readA, readB] = [readOf(a, node.attrs.axesA), readOf(b, node.attrs.axesB)];
    return { readA, readB, ...productLayout(readA.shape, readB.shape) };
}

// Where in its input an operand's element `flat` (an index of its shape as read, a GLSL
// expression) is.
export const elementOf = (glsl, read, flat) => (read.steps === null ? flat : offset(glsl, `(${flat})`, read.shape, read.steps));

// The step in an operand's input between neighbours along its dimension `dimension` as read.
export const stepOf = (read, dimension) => (read.steps === null ? stridesOf(read.shape) : read.steps).at(dimension);

/**
 * The sum of products of a product kernel (matmul, the convolutions), in the type its result's
 * dtype is calculated in: `start` declares it, `add(a, b)` is the line that adds the product of
 * two reads of its inputs (each widened to that type), `end` the lines after the loop, and
 * `result` is the result for source(), rounded to the dtype. Integer sums wrap in GLSL ES 3.00,
 * as the host's do. With a third input (dense, conv2dBias), the bias of the result's `unit` (the
 * index of its last axis) is added and rounded, then the activation applied, which keeps NaN as
 * relu does; `bias` is the input that holds it, in the draw.
 */
export function productSum(glsl, node, unit, bias = "input2") {
    const { dtype } = node.output;
    const type = glsl.computeOf(dtype);
    const [left, right, biases] = node.inputs;
    const [leftType, rightType] = [left, right].map((input) => glsl.computeOf(input.dtype));
    const end = [];
    let value = round(glsl, "sum", dtype);
    if (biases) {
        end.push(`${type} biased = ${round(glsl, `${value} + ${widen(glsl, `${bias}_at(${unit})`, biases.dtype, type)}`, dtype)};`);
        if (node.attrs.activation === "relu") {
            end.push(`biased = ${reluOf(glsl, "biased", type)};`);
        }
        value = "biased";
    }
    return {
        "start": `${type} sum = ${ZERO[type]};`,
        "add": (a, b) => `{ ${leftType} a = ${a}; ${rightType} b = ${b}; sum += ${widen(glsl, "a", left.dtype, type)} * ${widen(glsl, "b", right.dtype, type)}; }`,
        end,
        "result": { value, dtype }
    };
}

// matmul, dense and matmulTransposed: element (p, m, n) of `products` products of [M, K] x [K, N]
// (as read: productOperands()); b's matrix is the same for every product unless the product is
// batched. Element k of a's row is k steps of a's last dimension past its first, and of b's column
// k steps of b's second last.
export function matmulShader(node, target) {
    const glsl = new Glsl(target);
    const { readA, readB, "count": products, "rows": M, "inner": K, "columns": N, batched } = productOperands(node);
    const index = glsl.index;
    const sum = productSum(glsl, node, "n");
    const aStep = stepOf(readA, -1);
    const bStep = stepOf(readB, -2);
    const body = [
        `${index} p = ${products === 1 ? glsl.literal(0) : glsl.div("i", M * N)};`,
        `${index} m = ${glsl.mod(glsl.div("i", N), M)};`,
        `${index} n = ${glsl.mod("i", N)};`,
        `${index} aStart = ${elementOf(glsl, readA, glsl.code`p * ${M * K} + m * ${K}`)};`,
        `${index} bStart = ${elementOf(glsl, readB, batched ? glsl.code`p * ${K * N} + n` : "n")};`,
        sum.start,
        `${glsl.loop("k", K)} {`,
        `    ${sum.add(aStep === 1 ? "input0_at(aStart + k)" : glsl.code`input0_at(aStart + k * ${aStep})`, glsl.code`input1_at(bStart + k * ${bStep})`)}`,
        "}",
        ...sum.end
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": products * M * N, body, "results": [sum.result] });
}
