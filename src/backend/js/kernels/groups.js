// The groups of a reduction, for the "js" kernels that walk a tensor in row-major order a row of
// its last dimension at a time: where an element's group (or the element of a broadcast operand)
// is, is found once per row, and then moves by a fixed step from one element of the row to the
// next. No map from every element to its group is built. And the parts of such a kernel's work
// that threads share.

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import { keptSteps, stridesOf } from "../../../ops/reference/util.js";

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

// The groups of a reduction over `axes`: their number, how many elements each has, and where
// each element's group is (numbered in row-major order of the axes that are kept).
export function groupsOf(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const steps = keptSteps(shape, reduced);
    return {
        "count": sizeOf(shape.filter((_, axis) => !reduced.has(axis))),
        "size": sizeOf(shape.filter((_, axis) => reduced.has(axis))),
        "index": indexer(shape, steps)
    };
}

/**
 * A part of the work on a tensor of `shape` reduced into `groups` (groupsOf()): the slices
 * [start, end) along its first axis, which hold whole groups where that axis is kept (splitOf()
 * "slices"), as { first, count, from, to }: the groups [first, first + count) and the elements
 * [from, to) that hold them.
 */
export function slicesOf(shape, groups, start, end) {
    const [perSlice, slice] = [groups.count / shape[0], sizeOf(shape) / shape[0]];
    return { "first": start * perSlice, "count": (end - start) * perSlice, "from": start * slice, "to": end * slice };
}

// The whole of the work on a tensor of `shape` as a part (see slicesOf()): every group and element.
export const wholeOf = (shape, groups) => ({ "first": 0, "count": groups.count, "from": 0, "to": sizeOf(shape) });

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
