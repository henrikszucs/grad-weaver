// reduceMaxGrad, the gradient of reduceMax (max pooling's among them), in one pass over x: an
// invocation per group of x counts the elements that no other is larger than, then gives each
// element its share of the group's gradient. Neighbouring invocations take neighbouring groups,
// which under pooling are neighbouring channels. x, y, the gradient and the result share a dtype.

import { perElement, shaderFor } from "../wgsl/index.js";
import { reductionGeometry } from "./reduce.js";

export function reduceMaxGradShader(node, target) {
    const shader = shaderFor(target);
    const { dtype } = node.output;
    const { results, count, base, offset } = reductionGeometry(node.inputs[0].shape, node.attrs.axes);
    const main = perElement(results, shader.maxWorkgroups, "o");
    // 1 for an element of the largest, as the decomposition's 1 - (y > x): NaN and ties count.
    const largestAt = (at) => `select(1.0, 0.0, largest > ${shader.load(`input0[${at}]`, dtype)})`;
    const lines = [
        ...shader.buffers([dtype, dtype, dtype], [dtype]),
        "",
        ...main.lines,
        `    let start = ${base};`,
        `    let largest = ${shader.load("input1[o]", dtype)};`,
        `    let share = ${shader.load("input2[o]", dtype)};`,
        "    var ties = 0.0;",
        `    for (var r = 0u; r < ${count}u; r++) {`,
        `        ties += ${largestAt(`start + ${offset}`)};`,
        "    }",
        `    for (var r = 0u; r < ${count}u; r++) {`,
        `        let at = start + ${offset};`,
        `        output0[at] = ${shader.store(shader.round(`(share * ${largestAt("at")}) / ties`, dtype), dtype)};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": results * count };
}
