// The matrix product and the reductions on WebGL: each pixel computes one result element, a sum
// (or the largest value) over a loop of constant length, in the type its dtype is calculated in,
// rounded to the dtype once (glsl/values.js). WebGL has no shared memory, so there are no tiles;
// the GPU's texture cache serves the rows and columns that neighbouring pixels share.

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { Glsl, inputsOf, maxOf, offset, round, smallestOf, widen, ZERO } from "../glsl/index.js";

/**
 * The sum of products of a product kernel (matmul, the convolutions), in the type its result's
 * dtype is calculated in: `start` declares it, `add(a, b)` is the line that adds the product of
 * two reads of its inputs (each widened to that type), and `result` is the result for source(),
 * rounded to the dtype. Integer sums wrap in GLSL ES 3.00, as the host's do.
 */
export function productSum(glsl, node) {
    const { dtype } = node.output;
    const type = glsl.computeOf(dtype);
    const [left, right] = node.inputs;
    const [leftType, rightType] = [left, right].map((input) => glsl.computeOf(input.dtype));
    return {
        "start": `${type} sum = ${ZERO[type]};`,
        "add": (a, b) => `{ ${leftType} a = ${a}; ${rightType} b = ${b}; sum += ${widen(glsl, "a", left.dtype, type)} * ${widen(glsl, "b", right.dtype, type)}; }`,
        "result": { "value": round(glsl, "sum", dtype), dtype }
    };
}

// matmul: element (p, m, n) of `products` products of [M, K] x [K, N]; b's matrix is the same
// for every product unless the product is batched.
export function matmulShader(node, target) {
    const glsl = new Glsl(target);
    const [a, b] = node.inputs;
    const { "count": products, "rows": M, "inner": K, "columns": N, batched } = productLayout(a.shape, b.shape);
    const index = glsl.index;
    const sum = productSum(glsl, node);
    const body = [
        `${index} p = ${products === 1 ? glsl.literal(0) : glsl.div("i", M * N)};`,
        `${index} m = ${glsl.mod(glsl.div("i", N), M)};`,
        `${index} n = ${glsl.mod("i", N)};`,
        glsl.code`${index} aStart = p * ${M * K} + m * ${K};`,
        batched ? glsl.code`${index} bStart = p * ${K * N} + n;` : `${index} bStart = n;`,
        sum.start,
        `${glsl.loop("k", K)} {`,
        `    ${sum.add("input0_at(aStart + k)", glsl.code`input1_at(bStart + k * ${N})`)}`,
        "}"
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
    const reduced = new Set(normalizeAxes(node.attrs.axes, x.shape.length));
    const strides = stridesOf(x.shape);
    const keptAxes = x.shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    const keptShape = keptAxes.map((axis) => x.shape[axis]);
    const reducedShape = reducedAxes.map((axis) => x.shape[axis]);
    const count = sizeOf(reducedShape);
    const index = glsl.index;
    const xType = glsl.computeOf(x.dtype);
    const read = (element) => `input0_at(base + ${offset(glsl, element, reducedShape, reducedAxes.map((axis) => strides[axis]))})`;
    const body = [`${index} base = ${offset(glsl, "i", keptShape, keptAxes.map((axis) => strides[axis]))};`];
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
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(keptShape), body, "results": [{ "value": round(glsl, "result", dtype), dtype }] });
}
