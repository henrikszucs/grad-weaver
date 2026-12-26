// The ONNX ops that pick along an axis with an index for every position: GatherElements
// (takeAlong), ScatterElements with the reduction "add" (data plus addAlong's sums), and TopK
// (topK's values and argTopK's positions, int32 where the file's are int64). An index
// ONNX counts from the end gets the axis's size added, as Gather's does (shape.js), so that the
// values are ONNX's wherever ONNX defines them. Indices smaller than the data in an axis but the
// picked one take the part of the data they reach: GatherElements reads only it, and
// ScatterElements adds to nothing else.

import { isBatch } from "../../../../core/graph/batch.js";

const positive = (axis, rank) => (axis < 0 ? axis + rank : axis);

// The indices of input `index`, int32, with the axis's size added to those counted from the end.
function fromEnd(ctx, index, size) {
    const { ops } = ctx;
    const record = ctx.record(index);
    if (record.kind === "constant") {
        return ops.constant(record.values.map((each) => (each < 0 ? each + size : each)), record.shape, "int32");
    }
    const given = ops.cast(ctx.tensor(index), "int32");
    return ops.select(ops.less(given, 0), ops.add(given, size), given);
}

// The axis of the node's `axis` attribute in a value of `shape`, which must not be the batch's.
function axisIn(ctx, shape, verb) {
    const axis = positive(ctx.attr("axis", 0), shape.length);
    if (isBatch(shape[axis])) {
        throw ctx.fail(`${verb} along the batch`);
    }
    return axis;
}

// The axes but `axis` where indices of `shape` are shorter than `full`: [axis, length] each.
function shorter(shape, full, axis) {
    return shape.flatMap((size, each) => (each !== axis && !isBatch(size) && !isBatch(full[each]) && size < full[each] ? [[each, size]] : []));
}

function gatherElements(ctx) {
    const { ops } = ctx;
    let x = ctx.tensor(0);
    const axis = axisIn(ctx, x.shape, "picks");
    const indices = fromEnd(ctx, 1, x.shape[axis]);
    for (const [each, length] of shorter(indices.shape, x.shape, axis)) {
        x = ops.slice(x, each, 0, length);
    }
    return ops.takeAlong(x, indices, axis);
}

function scatterElements(ctx) {
    const { ops } = ctx;
    const reduction = ctx.attr("reduction", "none");
    if (reduction !== "add") {
        throw ctx.fail(`scatters with the reduction "${reduction}", where GradWeaver adds ("add") alone`);
    }
    const data = ctx.tensor(0);
    if (data.dtype === "bool") {
        throw ctx.fail("adds bools");
    }
    const axis = axisIn(ctx, data.shape, "scatters");
    const updates = ctx.tensor(2);
    let sums = ops.addAlong(updates, fromEnd(ctx, 1, data.shape[axis]), axis, data.shape[axis]);
    const short = shorter(updates.shape, data.shape, axis);
    if (short.length > 0) {
        const pads = data.shape.flatMap((size, each) => {
            const found = short.find(([at]) => at === each);
            return found === undefined ? [0, 0] : [0, size - found[1]];
        });
        sums = ops.pad(sums, pads, "constant", 0);
    }
    return ops.add(data, sums);
}

// k, an input, must be known when the model is imported. With sorted=0 the file takes the k best
// in any order, and ours are sorted. Of equal values the lower index comes first, as ONNX's TopK
// has it.
function topK(ctx) {
    const { ops } = ctx;
    const x = ctx.tensor(0);
    const axis = positive(ctx.attr("axis", -1), x.shape.length);
    if (isBatch(x.shape[axis])) {
        throw ctx.fail("picks the best along the batch");
    }
    const [k] = ctx.known(1, "k");
    if (isBatch(k)) {
        throw ctx.fail("takes the batch's size for its k, which is known only when the model runs");
    }
    const indices = ops.argTopK(x, Number(k), axis, ctx.attr("largest", 1) === 1);
    return [ops.takeAlong(x, indices, axis), indices];
}

export const PICKS = {
    "GatherElements": gatherElements,
    "ScatterElements": scatterElements,
    "TopK": topK
};
