// The matrix product and the reductions on WebGL: each pixel computes one result element, a sum
// (or the largest value) over a loop of constant length. WebGL has no shared memory, so there
// are no tiles; the GPU's texture cache serves the rows and columns that neighbouring pixels share.

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import { productLayout } from "../../../ops/definitions/linalg.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { Glsl, inputsOf, offset } from "../glsl/index.js";

// matmul: element (p, m, n) of `products` products of [M, K] x [K, N]; b's matrix is the same
// for every product unless the product is batched.
export function matmulShader(node, target) {
    const glsl = new Glsl(target);
    const [a, b] = node.inputs;
    const { "count": products, "rows": M, "inner": K, "columns": N, batched } = productLayout(a.shape, b.shape);
    const index = glsl.index;
    const body = [
        `${index} p = ${products === 1 ? glsl.literal(0) : glsl.div("i", M * N)};`,
        `${index} m = ${glsl.mod(glsl.div("i", N), M)};`,
        `${index} n = ${glsl.mod("i", N)};`,
        glsl.code`${index} aStart = p * ${M * K} + m * ${K};`,
        batched ? glsl.code`${index} bStart = p * ${K * N} + n;` : `${index} bStart = n;`,
        "float sum = 0.0;",
        `${glsl.loop("k", K)} {`,
        glsl.code`    sum += input0_at(aStart + k) * input1_at(bStart + k * ${N});`,
        "}"
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": products * M * N, body, "results": [{ "value": "sum", "dtype": node.output.dtype }] });
}

// reduceSum, reduceMean and reduceMax over any axes: result o is the reduction of the elements
// that share its index along the kept axes, which the loop walks in the reduced axes' order.
export function reduceShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const reduced = new Set(normalizeAxes(node.attrs.axes, x.shape.length));
    const strides = stridesOf(x.shape);
    const keptAxes = x.shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    const keptShape = keptAxes.map((axis) => x.shape[axis]);
    const reducedShape = reducedAxes.map((axis) => x.shape[axis]);
    const count = sizeOf(reducedShape);
    const index = glsl.index;
    const at = `input0_at(base + ${offset(glsl, "r", reducedShape, reducedAxes.map((axis) => strides[axis]))})`;
    const body = [`${index} base = ${offset(glsl, "i", keptShape, keptAxes.map((axis) => strides[axis]))};`];
    if (node.op === "reduceMax") {
        // From the first element (taking it twice changes nothing), or -Infinity for none.
        const start = count === 0 ? `${glsl.use("negativeInfinity")}()` : at.replace(/\br\b/g, glsl.literal(0));
        body.push(`float result = ${start};`, `${glsl.loop("r", count)} {`, `    result = ${glsl.use("maxF32")}(result, ${at});`, "}");
    } else {
        body.push("float result = 0.0;", `${glsl.loop("r", count)} {`, `    result += ${at};`, "}");
        if (node.op === "reduceMean") {
            // A mean of nothing is 0 / 0, NaN, as on the host.
            body.push(count === 0 ? `result = ${glsl.use("notANumber")}();` : `result = result / ${count}.0;`);
        }
    }
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(keptShape), body, "results": [{ "value": "result", "dtype": node.output.dtype }] });
}
