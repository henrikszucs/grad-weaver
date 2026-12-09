// Index arithmetic for shaders: the offset that an element reads when broadcasting, transposing
// or reducing, and the grid of workgroups that covers a number of invocations.

import { broadcastSteps, stridesOf } from "../../../ops/reference/util.js";

export { broadcastSteps };

/**
 * The offset that element `index` of a tensor of shape `shape` reads, when moving one step
 * along dimension d moves `steps[d]` elements in the data that is read. This one expression
 * serves broadcasting, transposing and reducing; only the steps differ (as in offsetMap()).
 */
export function offsetExpression(index, shape, steps) {
    const strides = stridesOf(shape);
    const terms = [];
    shape.forEach((size, dimension) => {
        if (steps[dimension] === 0 || size === 1) {
            return;
        }
        let coordinate = strides[dimension] === 1 ? index : `(${index} / ${strides[dimension]}u)`;
        if (dimension > 0) {
            coordinate = `(${coordinate} % ${size}u)`;
        }
        terms.push(steps[dimension] === 1 ? coordinate : `${coordinate} * ${steps[dimension]}u`);
    });
    return terms.length === 0 ? "0u" : terms.join(" + ");
}

/**
 * How to cover `count` invocations with workgroups of `size`: a grid that stays within the
 * device's limit per dimension, and the stride that turns a grid position into an index:
 * index = id.x + id.y * stride. The stride is the same for every count, so that it leaves the
 * source alone (kernels/batch-sizes.js): a grid of one row has no id.y but 0, and a grid of more
 * rows is as wide as the limit.
 */
export function gridFor(count, size, maxPerDimension) {
    const groups = Math.max(1, Math.ceil(count / size));
    const x = Math.min(groups, maxPerDimension);
    return { "workgroups": [x, Math.ceil(groups / x), 1], "stride": maxPerDimension * size };
}
