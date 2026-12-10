// Groups of elements on WebGL: the elements of a reduction that share their index along the kept
// axes (groupLayout()), which reductions and normalizations work on, and the passes of the
// kernels of composite ops (softmax.js, max-grad.js, normalize.js). A pixel computes one element,
// and WebGL has no shared memory, so a kernel that needs a statistic of each group (or row) draws
// it into its own texture first ("scratch0"), a pixel per group, then draws the result from it.

import { sizeOf } from "../../../core/graph/shape.js";
import { keptSteps } from "../../../ops/reference/util.js";
import { reductionAxes } from "../../gpu/geometry.js";
import { offset } from "../glsl/index.js";

/**
 * The groups of a reduction over `axes` of a shape: how many, their size, and GLSL offsets in a
 * Glsl's dialect: base(g), that of the first element of group g; element(e), that of its element
 * e from there; groupOf(i), the group of element i.
 */
export function groupLayout(glsl, shape, axes) {
    const { reduced, keptShape, keptStrides, reducedShape, reducedStrides } = reductionAxes(shape, axes);
    return {
        "groups": sizeOf(keptShape),
        "size": sizeOf(reducedShape),
        "base": (group) => offset(glsl, group, keptShape, keptStrides),
        "element": (element) => offset(glsl, element, reducedShape, reducedStrides),
        "groupOf": (index) => offset(glsl, index, shape, keptSteps(shape, reduced))
    };
}

// A pass of a group kernel: the source of `glsl`, reading `inputs` ({ count, dtype } each, with
// their names for passesKernel()), drawing `count` float32 values into `output`.
export function pass(glsl, { inputs, count, body, value, output }) {
    return {
        "source": glsl.source({ "inputs": inputs.map(([, input]) => input), count, body, "results": [{ value, "dtype": "float32" }] }),
        "inputs": inputs.map(([name]) => name),
        output
    };
}

// The scratch texture of `count` values, as an input of a pass.
export const scratchInput = (count) => ["scratch0", { count, "dtype": "float32" }];
