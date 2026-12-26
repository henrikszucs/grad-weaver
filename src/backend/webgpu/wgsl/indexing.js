// Index arithmetic for shaders: the offset that an element reads when broadcasting, transposing
// or reducing, or through a view of a slice; the grid of workgroups that covers a number of
// invocations, and the lines that shaders of one invocation per element, of a sum shared by a
// workgroup and of several passes over the same buffers are written with.

import { broadcastSteps, stridesOf } from "../../../ops/reference/util.js";
import { WORKGROUP } from "./shader.js";

export { broadcastSteps };

/**
 * The offset that element `index` of a tensor of shape `shape` reads, when moving one step
 * along dimension d moves `steps[d]` elements in the data that is read. This one expression
 * serves broadcasting, transposing and reducing; only the steps differ (as in offsetMap()).
 * Neighbouring dimensions that the data walks as one (a step along the outer passes the whole
 * inner one, or neither moves) are taken as one, with a division and a remainder fewer: a layer
 * normalization's statistics, read at (i / 301056u) * 3136u + ((i / 5376u) % 56u) * 56u +
 * ((i / 96u) % 56u), are read at (i / 96u).
 */
export function offsetExpression(index, shape, steps) {
    const merged = [];
    shape.forEach((size, dimension) => {
        const step = steps[dimension];
        const outer = merged.at(-1);
        if (size === 1) {
            return;
        }
        if (outer !== undefined && outer.step === step * size) {
            outer.size *= size;
            outer.step = step;
            return;
        }
        merged.push({ size, step });
    });
    const strides = stridesOf(merged.map(({ size }) => size));
    const terms = [];
    merged.forEach(({ size, step }, dimension) => {
        if (step === 0) {
            return;
        }
        let coordinate = strides[dimension] === 1 ? index : `(${index} / ${strides[dimension]}u)`;
        if (dimension > 0) {
            coordinate = `(${coordinate} % ${size}u)`;
        }
        terms.push(step === 1 ? coordinate : `${coordinate} * ${step}u`);
    });
    return terms.length === 0 ? "0u" : terms.join(" + ");
}

/**
 * Where element `index` of a value read through a view (core/compiler/views.js) is in the view's
 * source: the view's chain walked back from the value, at concrete `shapes`. A reshape keeps the
 * index, since it keeps the order of the elements; a slice takes it to its input's element, the
 * coordinates in its own shape along its input's strides, from its start on.
 */
export function viewIndex(index, { chain }, shapes) {
    let expression = index;
    for (let at = chain.length - 1; at >= 0; at--) {
        const { op, inputs, output, attrs } = chain[at];
        if (op !== "slice") {
            continue;
        }
        const from = shapes[inputs[0]];
        const strides = stridesOf(from);
        const axis = attrs.axis < 0 ? attrs.axis + from.length : attrs.axis;
        const inner = offsetExpression(/^\w+$/.test(expression) ? expression : `(${expression})`, shapes[output], strides);
        const start = attrs.start * strides[axis];
        expression = start === 0 ? inner : `${inner} + ${start}u`;
    }
    return expression;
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
 * first in main(). With `first`, the invocations take the `count` elements from `first` on (a
 * band of rowBands()).
 */
export function perElement(count, maxWorkgroups, name = "i", uses = [], first = 0) {
    const grid = gridFor(count, WORKGROUP, maxWorkgroups);
    const lines = [
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        ...uses,
        `    let ${name} = id.x + id.y * ${grid.stride}u${first > 0 ? ` + ${first}u` : ""};`,
        `    if (${name} >= ${first + count}u) {`,
        "        return;",
        "    }"
    ];
    return { lines, "workgroups": grid.workgroups };
}

// Rows walked at once slow each other, where each lies apart from the next: an invocation per row
// of neighbouring elements, each along its own, takes the longer per row the more rows a dispatch
// has, from about 16,384 rows on (4 times as long at 65,536 rows of 4,096 floats on an RTX 3090,
// whatever the buffer's size and the workgroups'; tests/bench/kernels/long-rows.mjs). Invocations that
// read beside their neighbours (rows along an inner axis) do not. So many long rows of neighbours
// go in bands, a dispatch each. At most MOST_BANDS, since each is a shader of its own.
const BAND = 16384;
const LONG_ROW = 128;
const MOST_BANDS = 16;

/**
 * The bands that `rows` rows of `length` elements, `inner` elements apart in a row, are walked
 * in by an invocation each: [first, count] each; one band of all rows where they are few or
 * short, or lie across each other (inner above 1).
 */
export function rowBands(rows, length, inner = 1) {
    if (rows <= BAND || length < LONG_ROW || inner !== 1) {
        return [[0, rows]];
    }
    const size = Math.max(BAND, WORKGROUP * Math.ceil(rows / MOST_BANDS / WORKGROUP));
    return Array.from({ "length": Math.ceil(rows / size) }, (_, band) => [band * size, Math.min(size, rows - band * size)]);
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
