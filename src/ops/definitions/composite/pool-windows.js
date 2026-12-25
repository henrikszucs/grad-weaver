// The windows of pooling (pool.js), along one spatial axis at a time: the axis of a value becomes
// two, [out, window], each window's positions on the second. They are made of slices, reshapes
// and joins only, so that their gradients are slices, pads and sums, which every backend runs as
// copies; picking the positions with indexSelect would make the gradient indexAdd, slow on a GPU.

import { getDType, integerRange } from "../../../core/dtype/index.js";
import { convolved } from "../conv-shapes.js";
import { filled } from "../rules.js";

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

/**
 * Where the windows go along each spatial axis of x [batch, ...sizes, channels]: { out, before,
 * after } for each, as a convolution's ("same" puts an odd padding's extra position after), or as
 * `pads` say ([before, after] per axis, in place of `padding`). With `ceilMode`, as PyTorch's
 * ceil_mode: a last window that only partly fits is kept where it starts inside x or its padding
 * before; `after` stays the padding given, which such a window may reach past.
 */
export function windowAxes(x, window, strides, padding, pads = null, ceilMode = false) {
    return window.map((size, axis) => {
        const placed = convolved(x[axis + 1], size, strides[axis], padding, 1, pads === null ? null : pads.slice(2 * axis, 2 * axis + 2));
        if (!ceilMode) {
            return placed;
        }
        const { before, after } = placed;
        let out = Math.ceil((x[axis + 1] + before + after - size) / strides[axis]) + 1;
        if ((out - 1) * strides[axis] >= x[axis + 1] + before) {
            out--;
        }
        return { out, before, after };
    });
}

/**
 * v with `axis` replaced by two, [out, window]: `out` windows of `window` positions, `stride`
 * apart, the first starting `before` positions ahead of v, positions outside v holding `fill`.
 * The axis is cut or padded to rows · stride positions and seen as [rows, stride]: position
 * k = q · stride + r of window o is then row o + q, column r. The positions with the same q are
 * the first columns of `out` rows from row q, a slice, and the slices are joined in order. Where
 * the windows tile the axis this is one reshape, after a slice that drops a rest.
 */
function windowsAlong(ops, v, axis, { out, before }, window, stride, fill) {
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
 * What average pooling divides each result position's window by, flat in the order of [...out]:
 * the number of its positions inside x, or with `countPadding` inside x and its padding (as
 * PyTorch's count_include_pad: not the positions past the padding that a last window of ceilMode
 * reaches); null where that is every window's size.
 */
export function windowCounts(x, window, strides, axes, countPadding = false) {
    const along = axes.map(({ out, before, after }, index) => Array.from({ "length": out }, (_, o) => {
        const start = o * strides[index] - before;
        const [first, end] = countPadding ? [-before, x[index + 1] + after] : [0, x[index + 1]];
        return Math.min(end, start + window[index]) - Math.max(first, start);
    }));
    if (along.every((counts, index) => counts.every((count) => count === window[index]))) {
        return null;
    }
    return along.reduce((products, counts) => products.flatMap((product) => counts.map((count) => product * count)), [1]);
}
