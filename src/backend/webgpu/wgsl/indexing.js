// Index arithmetic for shaders: the offset that an element reads when broadcasting, transposing
// or reducing, the grid of workgroups that covers a number of invocations, and the lines that
// shaders of one invocation per element, of a sum shared by a workgroup and of several passes
// over the same buffers are written with.

import { broadcastSteps, stridesOf } from "../../../ops/reference/util.js";
import { WORKGROUP } from "./shader.js";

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

/**
 * The head of a compute shader with one invocation per element (or row, or result) of `count`,
 * numbered `name`, on the grid gridFor() gives: { lines, workgroups }, the lines that open main(),
 * where invocations past `count` return, and the workgroups to dispatch. `uses` (usesOf()) come
 * first in main().
 */
export function perElement(count, maxWorkgroups, name = "i", uses = []) {
    const grid = gridFor(count, WORKGROUP, maxWorkgroups);
    const lines = [
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        ...uses,
        `    let ${name} = id.x + id.y * ${grid.stride}u;`,
        `    if (${name} >= ${count}u) {`,
        "        return;",
        "    }"
    ];
    return { lines, "workgroups": grid.workgroups };
}

/**
 * The lines of main() that combine the `sum` of each invocation of a workgroup in a tree, in its
 * `partial` (an array of WORKGROUP values in workgroup memory), with `combine(a, b)` (expressions
 * to an expression), halving the invocations that add, `index` wide, each step: partial[0] then
 * holds the whole.
 */
export function treeCombine(combine, index = "width") {
    return [
        "    partial[local.x] = sum;",
        "    workgroupBarrier();",
        `    for (var ${index} = ${WORKGROUP / 2}u; ${index} > 0u; ${index} = ${index} / 2u) {`,
        `        if (local.x < ${index}) {`,
        `            partial[local.x] = ${combine("partial[local.x]", `partial[local.x + ${index}]`)};`,
        "        }",
        "        workgroupBarrier();",
        "    }"
    ];
}

// The lines of main() that name each buffer of `names`, so that the layout WebGPU derives from a
// shader has them all: the passes of a kernel that bind the same buffers, each using only some.
export const usesOf = (names) => names.map((name) => `    _ = arrayLength(&${name});`);
