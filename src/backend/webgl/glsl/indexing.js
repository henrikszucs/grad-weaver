// Index arithmetic in GLSL: the offset that an element reads when broadcasting, transposing or
// reducing, as webgpu/wgsl/indexing.js writes it in WGSL, through a Glsl's dialect.

import { stridesOf } from "../../../ops/reference/util.js";

/**
 * The offset that element `index` (an expression) of a tensor of shape `shape` reads, when moving
 * one step along dimension d moves `steps[d]` elements in the data that is read.
 */
export function offset(glsl, index, shape, steps) {
    const strides = stridesOf(shape);
    const terms = [];
    shape.forEach((size, dimension) => {
        if (steps[dimension] === 0 || size === 1) {
            return;
        }
        let coordinate = glsl.div(index, strides[dimension]);
        if (dimension > 0) {
            coordinate = glsl.mod(coordinate, size);
        }
        terms.push(steps[dimension] === 1 ? coordinate : `${coordinate} * ${glsl.literal(steps[dimension])}`);
    });
    return terms.length === 0 ? glsl.literal(0) : terms.join(" + ");
}
