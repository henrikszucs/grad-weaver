// The windows of pooling (pool.js), along one spatial axis at a time: the axis of a value becomes
// two, [out, window], each window's positions on the second. They are made of slices, reshapes
// and joins only, so that their gradients are slices, pads and sums, which every backend runs as
// copies; picking the positions with indexSelect would make the gradient indexAdd, slow on a GPU.

import { getDType, integerRange } from "../../../core/dtype/index.js";
import { convolved } from "../conv-shapes.js";

// The value of a dtype that no other is above: -Infinity (a float without infinities rounds it to
// its lowest number), an integer dtype's smallest, or false (0). Max pooling pads with it, as
// reduceMax starts from it.
export function lowestOf(dtype) {
    const { kind } = getDType(dtype);
    if (kind === "bool") {
        return 0;
    }
    return kind === "int" ? integerRange(dtype).smallest : -Infinity;
}

// Where the windows go along each spatial axis of x [batch, ...sizes, channels]: { out, before,
// after } for each, as a convolution's ("same" puts an odd padding's extra position after).
export function windowAxes(x, window, strides, padding) {
    return window.map((size, axis) => convolved(x[axis + 1], size, strides[axis], padding));
}

// v with `before` and `after` elements of `value` around `axis`.
function filled(ops, v, axis, before, after, value) {
    if (before === 0 && after === 0) {
        return v;
    }
    const block = (count) => {
        const shape = [...v.shape];
        shape[axis] = count;
        return ops.broadcastTo(ops.constant(value, [], v.dtype), shape);
    };
    return ops.concat([...(before > 0 ? [block(before)] : []), v, ...(after > 0 ? [block(after)] : [])], axis);
}

/**
 * v with `axis` replaced by two, [out, window]: `out` windows of `window` positions, `stride`
 * apart, the first starting `before` positions ahead of v, positions outside v holding `fill`.
 * The axis is cut or padded to rows · stride positions and seen as [rows, stride]: position
 * k = q · stride + r of window o is then row o + q, column r. The positions with the same q are
 * the first columns of `out` rows from row q, a slice, and the slices are joined in order. Where
 * the windows tile the axis this is one reshape, after a slice that drops a rest.
 */
export function windowsAlong(ops, v, axis, { out, before }, window, stride, fill) {
    const n = v.shape[axis];
    const rows = out + Math.floor((window - 1) / stride);
    const kept = Math.min(n, rows * stride - before);
    const padded = filled(ops, kept < n ? ops.slice(v, axis, 0, kept) : v, axis, before, rows * stride - before - kept, fill);
    const grid = ops.reshape(padded, [...v.shape.slice(0, axis), rows, stride, ...v.shape.slice(axis + 1)]);
    const parts = [];
    for (let q = 0; q * stride < window; q++) {
        const columns = Math.min(stride, window - q * stride);
        const part = columns === stride ? grid : ops.slice(grid, axis + 1, 0, columns);
        parts.push(rows === out ? part : ops.slice(part, axis, q, out));
    }
    return parts.length === 1 ? parts[0] : ops.concat(parts, axis + 1);
}

/**
 * x [batch, ...sizes, channels] as its windows, [batch, out, window, out, window, ..., channels],
 * the padding holding `fill`; and the axes of the windows' positions, which pooling reduces.
 */
export function windowsOf(ops, x, window, strides, axes, fill) {
    let windows = x;
    window.forEach((size, index) => {
        windows = windowsAlong(ops, windows, 1 + 2 * index, axes[index], size, strides[index], fill);
    });
    return { windows, "reduced": window.map((_, index) => 2 + 2 * index) };
}

/**
 * The number of positions inside x of each result position's window, flat in the order of
 * [...out], or null where every window is inside x.
 */
export function insideCounts(x, window, strides, axes) {
    const along = axes.map(({ out, before }, index) => Array.from({ "length": out }, (_, o) => {
        const start = o * strides[index] - before;
        return Math.min(x[index + 1], start + window[index]) - Math.max(0, start);
    }));
    if (along.every((counts, index) => counts.every((count) => count === window[index]))) {
        return null;
    }
    return along.reduce((products, counts) => products.flatMap((product) => counts.map((count) => product * count)), [1]);
}
