// softmax and logSoftmax on WebGL, composite ops with a kernel of their own (as on WebGPU:
// webgpu/shaders/softmax.js), in two draws (groups.js pass()): a statistic of each row into the
// kernel's own texture, then each element from it. float32 only; it calculates in its own order,
// within the precision promised on a GPU of the decomposition.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { Glsl, inputsOf } from "../glsl/index.js";
import { pass, scratchInput } from "./groups.js";

/**
 * softmax and logSoftmax along an axis: first the largest value and the sum of the exps of the
 * shifted values of each row (two values a row), then each element from them.
 */
export function softmaxPasses(node, target) {
    const [x] = node.inputs;
    const along = normalizeAxis(node.attrs.axis, x.shape.length);
    const length = x.shape[along];
    const inner = sizeOf(x.shape.slice(along + 1));
    const rows = sizeOf(x.shape) / length;
    const input = [0, inputsOf(node)[0]];
    const statistics = new Glsl(target);
    const index = statistics.index;
    const at = (glsl, base, k) => glsl.code`input0_at(${base} + ${k} * ${inner})`;
    const first = pass(statistics, {
        "inputs": [input],
        "count": 2 * rows,
        "body": [
            `${index} r = ${statistics.div("i", 2)};`,
            statistics.code`${index} base = ${statistics.div("r", inner)} * ${length * inner} + ${statistics.mod("r", inner)};`,
            `float largest = ${at(statistics, "base", 0)};`,
            `${statistics.loop("k", length)} {`,
            `    largest = ${statistics.use("maxF32")}(largest, ${at(statistics, "base", "k")});`,
            "}",
            "float result = largest;",
            statistics.code`if (${statistics.mod("i", 2)} == ${1}) {`,
            "    result = 0.0;",
            `    ${statistics.loop("k", length)} {`,
            `        result += ${statistics.use("expF32")}(${at(statistics, "base", "k")} - largest);`,
            "    }",
            "}"
        ],
        "value": "result",
        "output": "scratch0"
    });
    const elements = new Glsl(target);
    const row = elements.code`${elements.div("i", length * inner)} * ${inner} + ${elements.mod("i", inner)}`;
    const second = pass(elements, {
        "inputs": [input, scratchInput(2 * rows)],
        "count": sizeOf(x.shape),
        "body": [
            `${elements.index} r = ${row};`,
            elements.code`float shifted = input0_at(i) - input1_at(r * ${2});`,
            elements.code`float sum = input1_at(r * ${2} + ${1});`
        ],
        "value": node.op === "logSoftmax" ? `shifted - ${elements.use("logF32")}(sum)` : `${elements.use("expF32")}(shifted) / sum`,
        "output": "result"
    });
    return { "passes": [first, second], "scratch": [{ "count": 2 * rows }] };
}
