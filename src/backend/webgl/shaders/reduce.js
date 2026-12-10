// The reductions on WebGL (reduceSum, reduceMean, reduceMax), directly: each pixel computes one
// result element, the reduction of the elements of its group (groups.js groupLayout()) over a loop
// of constant length, in the type its dtype is calculated in, rounded to the dtype once
// (glsl/values.js). Those of few long sums are split into chunks in reduce-split.js.

import { Glsl, inputsOf, maxOf, round, smallestOf, widen, ZERO } from "../glsl/index.js";
import { groupLayout } from "./groups.js";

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
