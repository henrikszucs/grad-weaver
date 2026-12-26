// The ops that pick and count in ONNX: gather, indexSelect and takeAlong (an index that names no
// row picks zeros, as ours does, where ONNX's Gather and GatherElements leave it undefined: a Where
// around them), addAlong (ScatterElements with the reduction "add", into zeros), indexMax (with
// the reduction "max", into the dtype's smallest), argMax and
// argSort (ArgMax, and TopK of the whole axis, whose int64 indices are cast to our int32), dim
// (Shape of one axis), cumulativeSum (CumSum), and
// resample, which ONNX's Resize cannot do with every filter: a MatMul by its table of taps along
// the axis, the table every backend builds (resample-taps.js), so the weights are the same.

import { tapsOfNode } from "../../../ops/definitions/resample-taps.js";
import { smallestOf } from "../../../ops/reference/util.js";
import { attribute, onnxDType } from "./graph.js";

// The indices as int64, and where each names a row of `size`: { safe, valid }, safe 0 where not.
function checkedIndices(ctx, indices, size) {
    const index = ctx.node("Cast", [ctx.ref(indices)], { "to": attribute.int(7) });
    const valid = ctx.node("And", [ctx.node("GreaterOrEqual", [index, ctx.int64([0], true)]), ctx.node("Less", [index, ctx.int64([size], true)])]);
    return { "safe": ctx.node("Where", [valid, index, ctx.int64([0], true)]), valid };
}

// Rows of x, zeros where an index names none: x [rows, ...row], the result [...indices, ...row].
function gather(node, ctx) {
    const [x, indices] = node.inputs;
    const { safe, valid } = checkedIndices(ctx, indices, x.shape[0]);
    const picked = ctx.node("Gather", [ctx.ref(x), safe], { "axis": attribute.int(0) });
    const extra = x.shape.length - 1;
    const mask = extra === 0 ? valid : ctx.node("Unsqueeze", [valid, ctx.int64(Array.from({ "length": extra }, (_, axis) => indices.shape.length + axis))]);
    return ctx.node("Where", [mask, picked, ctx.scalar(0, node.outputs[0].dtype)]);
}

// Slices along `axis` by a list of indices, zeros where an index names none.
function indexSelect(node, ctx) {
    const [x, indices] = node.inputs;
    const axis = node.attrs.axis < 0 ? node.attrs.axis + x.shape.length : node.attrs.axis;
    const { safe, valid } = checkedIndices(ctx, indices, x.shape[axis]);
    const picked = ctx.node("Gather", [ctx.ref(x), safe], { "axis": attribute.int(axis) });
    const shape = x.shape.map((_, each) => (each === axis ? indices.shape[0] : 1));
    const mask = ctx.node("Reshape", [valid, ctx.int64(shape)]);
    return ctx.node("Where", [mask, picked, ctx.scalar(0, node.outputs[0].dtype)]);
}

// Zeros of a node's result, its shape with the batch in it.
const zerosOf = (node, ctx) => ctx.node("Expand", [ctx.scalar(0, node.outputs[0].dtype), ctx.shapeOf(node.outputs[0].shape)]);

// Elements along `axis` at an index for every position, zeros where an index names none.
function takeAlong(node, ctx) {
    const [x, indices] = node.inputs;
    const axis = node.attrs.axis < 0 ? node.attrs.axis + x.shape.length : node.attrs.axis;
    if (x.shape[axis] === 0) {
        return zerosOf(node, ctx);
    }
    const { safe, valid } = checkedIndices(ctx, indices, x.shape[axis]);
    const picked = ctx.node("GatherElements", [ctx.ref(x), safe], { "axis": attribute.int(axis) });
    return ctx.node("Where", [valid, picked, ctx.scalar(0, node.outputs[0].dtype)]);
}

// Values added up into place along `axis`: ScatterElements with the reduction "add" into zeros, a
// value whose index names no position becoming a 0 added at position 0.
function addAlong(node, ctx) {
    const [values, indices] = node.inputs;
    const dtype = node.outputs[0].dtype;
    const axis = node.attrs.axis < 0 ? node.attrs.axis + values.shape.length : node.attrs.axis;
    if (node.attrs.size === 0) {
        return zerosOf(node, ctx);
    }
    const { safe, valid } = checkedIndices(ctx, indices, node.attrs.size);
    const kept = ctx.node("Where", [valid, ctx.as(values, dtype), ctx.scalar(0, dtype)]);
    return ctx.node("ScatterElements", [zerosOf(node, ctx), safe, kept], { "axis": attribute.int(axis), "reduction": attribute.string("add") });
}

// The largest of the slices put into place along `axis`: ScatterElements with the reduction "max"
// (from opset 18) into the dtype's smallest, the list of indices reshaped and expanded to the
// values' shape, a value whose index names no place becoming the smallest put at place 0. Which of
// NaN, -0 and +0 a place keeps is the runtime's. Bools are taken as uint8.
function indexMax(node, ctx) {
    const [values, indices] = node.inputs;
    const dtype = node.outputs[0].dtype;
    const within = dtype === "bool" ? "uint8" : dtype;
    const axis = node.attrs.axis < 0 ? node.attrs.axis + values.shape.length : node.attrs.axis;
    const smallest = ctx.scalar(smallestOf(within), within);
    let result = ctx.node("Expand", [smallest, ctx.shapeOf(node.outputs[0].shape)]);
    if (node.attrs.size > 0 && values.shape[axis] > 0) {
        if (ctx.opset < 18) {
            throw ctx.refuse(`op "indexMax" needs opset 18 or later, whose ScatterElements takes the reduction "max", not opset ${ctx.opset}`);
        }
        const { safe, valid } = checkedIndices(ctx, indices, node.attrs.size);
        const view = ctx.int64(values.shape.map((_, each) => (each === axis ? indices.shape[0] : 1)));
        const places = ctx.node("Expand", [ctx.node("Reshape", [safe, view]), ctx.shapeOf(values.shape)]);
        const kept = ctx.node("Where", [ctx.node("Reshape", [valid, view]), ctx.as(values, within), smallest]);
        result = ctx.node("ScatterElements", [result, places, kept], { "axis": attribute.int(axis), "reduction": attribute.string("max") });
    }
    return within === dtype ? result : ctx.node("Cast", [result], { "to": attribute.int(onnxDType(dtype)) });
}

// The weights of a resample node as a matrix [input positions, result positions], from its taps.
function tapsMatrix(node) {
    const [x] = node.inputs;
    const axis = node.attrs.axis < 0 ? node.attrs.axis + x.shape.length : node.attrs.axis;
    const { count, taps, indices, weights } = tapsOfNode(x.shape, node.attrs, node.outputs[0].dtype);
    const inputs = x.shape[axis];
    const results = node.outputs[0].shape[axis];
    const matrix = new Float64Array(inputs * results);
    for (let row = 0; row < count; row++) {
        for (let slot = 0; slot < taps && indices[row * taps + slot] >= 0; slot++) {
            const other = indices[row * taps + slot];
            // Transposed, each input position lists the result positions it feeds.
            const [input, result] = node.attrs.transposed ? [row, other] : [other, row];
            matrix[input * results + result] += weights[row * taps + slot];
        }
    }
    return { axis, inputs, results, matrix };
}

function resample(node, ctx) {
    const dtype = node.outputs[0].dtype;
    const rank = node.inputs[0].shape.length;
    const { axis, inputs, results, matrix } = tapsMatrix(node);
    // The axis moved last, multiplied by the matrix, and moved back.
    const order = [...Array.from({ "length": rank }, (_, each) => each).filter((each) => each !== axis), axis];
    const back = order.map((_, position) => order.indexOf(position));
    const moved = ctx.node("Transpose", [ctx.as(node.inputs[0], dtype)], { "perm": attribute.ints(order) });
    const product = ctx.node("MatMul", [moved, ctx.constant(matrix, [inputs, results], dtype)]);
    return ctx.node("Transpose", [product], { "perm": attribute.ints(back) });
}

export const PICKS = {
    gather,
    indexSelect,
    takeAlong,
    addAlong,
    indexMax,
    resample,
    "argMax": (node, ctx) => ctx.as64(ctx.node("ArgMax", [ctx.ref(node.inputs[0])], { "axis": attribute.int(node.attrs.axis), "keepdims": attribute.int(node.attrs.keepDims ? 1 : 0) }), node.outputs[0].dtype),
    // TopK puts the lower index first of equal values, as argSort does; where it puts NaN is the
    // runtime's. It takes no bools: those are sorted as uint8.
    "argSort": (node, ctx) => {
        const [x] = node.inputs;
        const axis = node.attrs.axis < 0 ? node.attrs.axis + x.shape.length : node.attrs.axis;
        const values = x.dtype === "bool" ? ctx.as(x, "uint8") : ctx.ref(x);
        const order = { "axis": attribute.int(axis), "largest": attribute.int(node.attrs.descending ? 1 : 0), "sorted": attribute.int(1) };
        const [, indices] = ctx.node("TopK", [values, ctx.int64([x.shape[axis]])], order, { "outputs": 2 });
        return ctx.as64(indices, node.outputs[0].dtype);
    },
    "dim": (node, ctx) => {
        const axis = node.attrs.axis < 0 ? node.attrs.axis + node.inputs[0].shape.length : node.attrs.axis;
        const size = ctx.node("Shape", [ctx.ref(node.inputs[0])], { "start": attribute.int(axis), "end": attribute.int(axis + 1) });
        return ctx.as64(ctx.node("Reshape", [size, ctx.int64([])]), node.outputs[0].dtype);
    },
    "cumulativeSum": (node, ctx) => ctx.node("CumSum", [ctx.as(node.inputs[0], node.outputs[0].dtype), ctx.int64([node.attrs.axis], true)], {
        "exclusive": attribute.int(node.attrs.exclusive ? 1 : 0),
        "reverse": attribute.int(node.attrs.reverse ? 1 : 0)
    })
};
