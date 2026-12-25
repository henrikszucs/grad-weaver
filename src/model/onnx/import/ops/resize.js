// ONNX's Resize as a product by a table of weights per axis (decision 11 of the model formats plan):
// the table built at import, from ONNX's arithmetic for the file's mode (nearest with its rounding,
// linear, cubic with its coefficient and exclude_outside) and coordinate transformation
// (half_pixel, pytorch_half_pixel, align_corners, asymmetric), as ONNX's reference computes it, the
// edges repeated; each resized axis moved last, multiplied by its table [input, output], and moved
// back. No op changes, so every backend runs it; a table holds input × output values per axis.
// Antialiasing, tf_crop_and_resize and the batch resized are refused by name.

import { castValues, getDType } from "../../../../core/dtype/index.js";
import { isBatch } from "../../../../core/graph/batch.js";

const positive = (axis, rank) => (axis < 0 ? axis + rank : axis);

// Where output position `at` of `out` reads on an axis of `size`, by the transformation.
function sourceOf(mode, at, size, out, scale) {
    switch (mode) {
        case "half_pixel": return (at + 0.5) / scale - 0.5;
        case "pytorch_half_pixel": return out > 1 ? (at + 0.5) / scale - 0.5 : 0;
        case "align_corners": return out === 1 ? 0 : at * (size - 1) / (out - 1);
        case "asymmetric": return at / scale;
        default: return undefined;
    }
}

const ROUNDING = {
    "round_prefer_floor": (x) => (x - Math.floor(x) === 0.5 ? Math.floor(x) : Math.round(x)),
    "round_prefer_ceil": (x) => Math.round(x),
    "floor": Math.floor,
    "ceil": Math.ceil
};

// Keys's cubic of coefficient a, at distance t.
function cubic(t, a) {
    const x = Math.abs(t);
    if (x <= 1) {
        return ((a + 2) * x - (a + 3)) * x * x + 1;
    }
    return x < 2 ? ((a * x - 5 * a) * x + 8 * a) * x - 4 * a : 0;
}

/** The table of a resized axis of `size` to `out`: [size, out] weights, column per output position. */
function tableOf(size, out, scale, { mode, transform, rounding, a, exclude }) {
    const table = new Float64Array(size * out);
    const clamp = (index) => Math.min(Math.max(index, 0), size - 1);
    for (let at = 0; at < out; at++) {
        const x = sourceOf(transform, at, size, out, scale);
        if (mode === "nearest") {
            table[clamp(ROUNDING[rounding](x)) * out + at] = 1;
            continue;
        }
        const base = Math.floor(x);
        const taps = mode === "linear" ? [[base, 1 - (x - base)], [base + 1, x - base]]
            : [-1, 0, 1, 2].map((offset) => [base + offset, cubic(x - (base + offset), a)]);
        const kept = exclude ? taps.filter(([index]) => index >= 0 && index < size) : taps;
        const total = exclude ? kept.reduce((sum, [, weight]) => sum + weight, 0) : 1;
        for (const [index, weight] of kept) {
            table[clamp(index) * out + at] += weight / total;
        }
    }
    return table;
}

function resize(ctx) {
    const { ops } = ctx;
    const { tensor, perm } = ctx.layout(0);
    const shape = perm ? perm.map((axis) => tensor.shape[axis]) : tensor.shape;
    const rank = shape.length;
    const settings = {
        "mode": ctx.attr("mode", "nearest"),
        "transform": ctx.attr("coordinate_transformation_mode", "half_pixel"),
        "rounding": ctx.attr("nearest_mode", "round_prefer_floor"),
        "a": ctx.attr("cubic_coeff_a", -0.75),
        "exclude": Boolean(ctx.attr("exclude_outside", 0))
    };
    if (ctx.attr("antialias", 0) || sourceOf(settings.transform, 0, 2, 2, 1) === undefined || !["nearest", "linear", "cubic"].includes(settings.mode)) {
        throw ctx.fail(ctx.attr("antialias", 0) ? "resizes with antialiasing, which is not read yet" : `resizes with mode "${settings.mode}" and transformation "${settings.transform}", which are not read`);
    }
    if (ctx.attr("keep_aspect_ratio_policy", "stretch") !== "stretch") {
        throw ctx.fail("keeps an aspect ratio (keep_aspect_ratio_policy), where sizes are read as given");
    }
    const axes = (ctx.attr("axes", null) ?? shape.map((_, axis) => axis)).map((axis) => positive(axis, rank));
    // Scales from opset 11 the third input (the second at 10), sizes the fourth; either may be empty.
    const scaleIndex = ctx.opset >= 11 ? 2 : 1;
    const given = ctx.has(scaleIndex) && ctx.known(scaleIndex, "scales").length > 0 ? ctx.known(scaleIndex, "scales") : null;
    const sizes = given === null ? ctx.known(3, "sizes") : null;
    let result = tensor;
    axes.forEach((axis, index) => {
        const size = shape[axis];
        // The batch stays as it is: a scale of 1, or the size it has (the batch symbol, a shape's).
        if (isBatch(size) || isBatch(sizes?.[index])) {
            // In a file of a fixed batch, the sizes name the batch by its number.
            if (sizes ? sizes[index] !== size && sizes[index] !== ctx.fixedBatch : given[index] !== 1) {
                throw ctx.fail("resizes the batch");
            }
            return;
        }
        const out = sizes ? sizes[index] : Math.floor(size * given[index]);
        const scale = sizes ? out / size : given[index];
        if (out === size && scale === 1) {
            return;
        }
        const inner = perm ? perm[axis] : axis;
        const order = [...Array.from({ "length": rank }, (_, each) => each).filter((each) => each !== inner), inner];
        const back = order.map((_, position) => order.indexOf(position));
        const table = ops.constant(castValues(tableOf(size, out, scale, settings), result.dtype), [size, out], result.dtype);
        const last = inner === rank - 1;
        // Through the context's transpose, so that one axis's move back and the next one's meet as one.
        const product = ops.matmul(last ? result : ctx.transpose(result, order), table);
        result = last ? product : ctx.transpose(product, back);
    });
    if (getDType(result.dtype).kind !== "float") {
        throw ctx.fail("resizes integers, where floats are read");
    }
    return ctx.permuted(result, perm);
}

export const RESIZE = { "Resize": resize };
