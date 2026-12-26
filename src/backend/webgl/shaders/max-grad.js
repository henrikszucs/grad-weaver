// reduceMaxGrad on WebGL, a composite op with a kernel of its own (as on WebGPU:
// webgpu/shaders/max-grad.js), in two draws (groups.js pass()): a count of each group into the
// kernel's own texture, then each element from it. float32 only.

import { Glsl, inputsOf } from "../glsl/index.js";
import { groupLayout, pass, scratchInput } from "./groups.js";

/**
 * reduceMaxGrad, the gradient of reduceMax (max pooling's among them): first how many elements of
 * each group no other is larger than (y is the largest), then each element's share of its group's
 * gradient, as the decomposition's 1 - (y > x): NaN and ties count (tieF32(), on the bits in GLSL ES
 * 3.00).
 */
export function reduceMaxGradPasses(node, target) {
    const [x, y, gradient] = inputsOf(node);
    const ties = new Glsl(target);
    const groups = groupLayout(ties, node.inputs[0].shape, node.attrs.axes);
    const first = pass(ties, {
        "inputs": [[0, x], [1, y]],
        "count": groups.groups,
        "body": [
            `${ties.index} base = ${groups.base("i")};`,
            "float largest = input1_at(i);",
            "float count = 0.0;",
            `${ties.loop("e", groups.size)} {`,
            `    count += ${ties.use("tieF32")}(largest, input0_at(base + ${groups.element("e")}));`,
            "}"
        ],
        "value": "count",
        "output": "scratch0"
    });
    const shares = new Glsl(target);
    const layout = groupLayout(shares, node.inputs[0].shape, node.attrs.axes);
    const second = pass(shares, {
        "inputs": [[0, x], [1, y], [2, gradient], scratchInput(groups.groups)],
        "count": x.count,
        "body": [
            `${shares.index} g = ${layout.groupOf("i")};`,
            `float largest = ${shares.use("tieF32")}(input1_at(g), input0_at(i));`
        ],
        "value": "input2_at(g) * largest / input3_at(g)",
        "output": "result"
    });
    return { "passes": [first, second], "scratch": [{ "count": groups.groups }] };
}
