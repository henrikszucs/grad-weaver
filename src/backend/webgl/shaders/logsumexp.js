// The kernel of the composite op logSumExp on WebGL (ops/definitions/composite/reduce.js), for
// float32, over any axes (groups.js): a pixel per group finds its largest value, then adds up the
// exps shifted by it, as the decomposition does; by 0 where the largest is not finite (from its bits
// on WebGL 2, whose decomposition tests that on the GPU too; GLSL ES 1.00 sees no bits, and
// "webgl" promises no infinities, so it always shifts). Lowered, its isFinite ran on the host on
// "webgl", which a loss of classes then waited for in every step. Within the precision promised
// on a GPU of the decomposition. Other dtypes are lowered to it by the compiler.

import { Glsl, inputsOf } from "../glsl/index.js";
import { groupLayout, pass } from "./groups.js";

// logSumExp of each group: one pass, a pixel per group.
export function logSumExpPasses(node, target) {
    const glsl = new Glsl(target);
    const groups = groupLayout(glsl, node.inputs[0].shape, node.attrs.axes);
    const at = `input0_at(base + ${groups.element("e")})`;
    const finite = glsl.version === 2 ? "(floatBitsToUint(largest) & 0x7fffffffu) < 0x7f800000u" : "true";
    // Of no elements, the largest is the smallest value and the sum 0: log(0), -Infinity.
    const body = groups.size === 0
        ? [`float result = ${glsl.use("logF32")}(0.0);`]
        : [
            `${glsl.index} base = ${groups.base("i")};`,
            // The first element's index, in the dialect's index type (GLSL ES 1.00's floats).
            `float largest = input0_at(base + ${groups.element(glsl.version === 2 ? "0" : "0.0")});`,
            `${glsl.loop("e", groups.size)} {`,
            `    largest = ${glsl.use("maxF32")}(largest, ${at});`,
            "}",
            `float shift = ${finite} ? largest : 0.0;`,
            "float sum = 0.0;",
            `${glsl.loop("e", groups.size)} {`,
            `    sum += ${glsl.use("expF32")}(${at} - shift);`,
            "}",
            `float result = ${glsl.use("logF32")}(sum) + shift;`
        ];
    return {
        "passes": [pass(glsl, {
            "inputs": [[0, inputsOf(node)[0]]],
            "count": groups.groups,
            body,
            "value": "result",
            "output": "result"
        })]
    };
}
