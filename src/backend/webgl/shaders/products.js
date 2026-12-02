// The matrix product and the reductions on WebGL: each pixel computes one result element, a sum
// (or the largest value) over a loop of constant length, in the type its dtype is calculated in,
// rounded to the dtype once (glsl/values.js). WebGL has no shared memory, so there are no tiles;
// the GPU's texture cache serves the rows and columns that neighbouring pixels share. A Dense
// layer as one op (dense, ops/rewrites.js) is the product with its bias and activation.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { Glsl, inputsOf, maxOf, round, smallestOf, widen, ZERO } from "../glsl/index.js";
import { groupLayout } from "./groups.js";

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
            end.push(`biased = biased < ${ZERO[type]} ? ${ZERO[type]} : biased;`);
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

// matmul: element (p, m, n) of `products` products of [M, K] x [K, N]; b's matrix is the same
// for every product unless the product is batched.
export function matmulShader(node, target) {
    const glsl = new Glsl(target);
    const [a, b] = node.inputs;
    const { "count": products, "rows": M, "inner": K, "columns": N, batched } = productLayout(a.shape, b.shape);
    const index = glsl.index;
    const sum = productSum(glsl, node, "n");
    const body = [
        `${index} p = ${products === 1 ? glsl.literal(0) : glsl.div("i", M * N)};`,
        `${index} m = ${glsl.mod(glsl.div("i", N), M)};`,
        `${index} n = ${glsl.mod("i", N)};`,
        glsl.code`${index} aStart = p * ${M * K} + m * ${K};`,
        batched ? glsl.code`${index} bStart = p * ${K * N} + n;` : `${index} bStart = n;`,
        sum.start,
        `${glsl.loop("k", K)} {`,
        `    ${sum.add("input0_at(aStart + k)", glsl.code`input1_at(bStart + k * ${N})`)}`,
        "}",
        ...sum.end
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": products * M * N, body, "results": [sum.result] });
}

// reduceSum, reduceMean and reduceMax over any axes: result o is the reduction of the elements
// that share its index along the kept axes, which the loop walks in the reduced axes' order.
export function reduceShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const type = glsl.computeOf(dtype);
    const groups = groupLayout(glsl, x.shape, node.attrs.axes);
    const count = groups.size;
    const xType = glsl.computeOf(x.dtype);
    const read = (element) => `input0_at(base + ${groups.element(element)})`;
    const body = [`${glsl.index} base = ${groups.base("i")};`];
    const each = [`    ${xType} x = ${read("r")};`];
    if (node.op === "reduceMax") {
        // From the first element (taking it twice changes nothing), or the smallest value for none.
        if (count === 0) {
            body.push(`${type} result = ${smallestOf(glsl, dtype)};`);
        } else {
            body.push(`${xType} first = ${read(glsl.literal(0))};`, `${type} result = ${widen(glsl, "first", x.dtype, type)};`);
        }
        each.push(`    result = ${maxOf(glsl, "result", widen(glsl, "x", x.dtype, type), dtype)};`);
    } else {
        body.push(`${type} result = ${ZERO[type]};`);
        each.push(`    result += ${widen(glsl, "x", x.dtype, type)};`);
    }
    body.push(`${glsl.loop("r", count)} {`, ...each, "}");
    if (node.op === "reduceMean") {
        // A mean of nothing is 0 / 0, NaN, as on the host.
        body.push(count === 0 ? `result = ${glsl.use("notANumber")}();` : `result = result / ${count}.0;`);
    }
    return glsl.source({ "inputs": inputsOf(node), "count": groups.groups, body, "results": [{ "value": round(glsl, "result", dtype), dtype }] });
}
