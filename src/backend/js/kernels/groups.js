// The groups of a reduction, for the "js" kernels that walk a tensor in row-major order a row of
// its last dimension at a time: where an element's group (or the element of a broadcast operand)
// is, is found once per row, and then moves by a fixed step from one element of the row to the
// next. No map from every element to its group is built.

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";

/**
 * For element i of a tensor of `shape`, in row-major order, the index into another tensor that
 * moves `steps[d]` elements along each dimension d (0 where it does not vary): the group of a
 * reduction, or the element of a broadcast operand. `at(i)` is element i's index, and `step` how
 * far the index moves from one element of a row to the next.
 */
export function indexer(shape, steps) {
    const strides = stridesOf(shape);
    const last = shape.length - 1;
    const terms = shape.map((size, dimension) => [strides[dimension], size, steps[dimension]]).filter(([, size, step]) => step !== 0 && size > 1);
    const at = (i) => {
        let index = 0;
        for (const [stride, size, step] of terms) {
            index += (Math.floor(i / stride) % size) * step;
        }
        return index;
    };
    return { at, "step": last >= 0 && shape[last] > 1 ? steps[last] : 0 };
}

// Calls visit(start, end) for each row of the last dimension of a tensor of `shape`, of the
// elements [from, to) (whole rows).
export function forEachRow(shape, visit, from = 0, to = sizeOf(shape)) {
    const length = shape.length === 0 ? 1 : shape[shape.length - 1];
    for (let start = from; start < to; start += length) {
        visit(start, start + length);
    }
}

// The steps that broadcast a tensor of shape `shape` to `resultShape`: 0 along the dimensions
// it is repeated along.
export function broadcastSteps(shape, resultShape) {
    const strides = stridesOf(shape);
    const lead = resultShape.length - shape.length;
    return resultShape.map((_, dimension) => (dimension < lead || shape[dimension - lead] === 1 ? 0 : strides[dimension - lead]));
}

// The groups of a reduction over `axes`: their number, how many elements each has, and where
// each element's group is (numbered in row-major order of the axes that are kept).
export function groupsOf(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const keptShape = shape.filter((_, axis) => !reduced.has(axis));
    const keptStrides = stridesOf(keptShape);
    let kept = 0;
    const steps = shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++]));
    return {
        "count": sizeOf(keptShape),
        "size": sizeOf(shape.filter((_, axis) => reduced.has(axis))),
        "index": indexer(shape, steps)
    };
}

/**
 * How threads can share a reduction over `axes` without changing the order in which any group's
 * elements are combined: "slices" where the first axis is kept (a slice along it holds whole
 * groups, which are a block of the groups), "columns" where only leading axes are reduced (each
 * group is a column of the rows, summed row by row), or null.
 */
export function splitOf(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    if (reduced.size === 0 || reduced.size === shape.length) {
        return null;
    }
    if (shape.length >= 2 && !reduced.has(0)) {
        return "slices";
    }
    return shape.every((_, axis) => reduced.has(axis) === axis < reduced.size) ? "columns" : null;
}
