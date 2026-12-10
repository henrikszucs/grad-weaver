// The kernel of the composite ops softmax and logSoftmax (ops/definitions/composite/softmax.js), for
// float32. It calculates in f32 in its own order, which is within the precision promised on a
// GPU of the decomposition. Other dtypes are lowered to the decomposition by the compiler.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { perElement, Shader } from "../wgsl/index.js";

/**
 * softmax and logSoftmax: one invocation per row along the axis, which finds the largest value,
 * adds up the exps of the shifted values, and writes the results.
 */
export function softmaxShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const along = normalizeAxis(node.attrs.axis, x.shape.length);
    const length = x.shape[along];
    const inner = sizeOf(x.shape.slice(along + 1));
    const rows = length === 0 ? 0 : sizeOf(x.shape) / length;
    const main = perElement(rows, shader.maxWorkgroups, "r");
    const exp = (x) => shader.math("expF32", x);
    const result = node.op === "logSoftmax" ? "shifted - logSum" : `${exp("shifted")} / sum`;
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        ...main.lines,
        `    let base = (r / ${inner}u) * ${length * inner}u + r % ${inner}u;`,
        "    var largest = input0[base];",
        `    for (var k = 1u; k < ${length}u; k++) {`,
        `        largest = ${shader.max("largest", `input0[base + k * ${inner}u]`, "f32")};`,
        "    }",
        "    var sum = 0.0;",
        `    for (var k = 0u; k < ${length}u; k++) {`,
        `        sum += ${exp(`input0[base + k * ${inner}u] - largest`)};`,
        "    }",
        `    let logSum = ${shader.math("logF32", "sum")};`,
        `    for (var k = 0u; k < ${length}u; k++) {`,
        `        let at = base + k * ${inner}u;`,
        "        let shifted = input0[at] - largest;",
        `        output0[at] = ${result};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": rows };
}
