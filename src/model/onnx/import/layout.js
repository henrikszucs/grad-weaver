// The layout pass of an ONNX import: a value of the graph may stand for the file's value transposed
// ({ kind: "tensor", tensor, perm }: the file's value is transpose(tensor, perm), its axis a the
// tensor's axis perm[a]), as a convolution's result does, channels last where the file has it
// channels first. The ops that do not care (the element-wise ones) compute on the tensor as it is
// and give the same perm; those of an axis (concatenations, softmax, reductions, normalizations,
// the pools) take it moved by perm; the others get the file's layout, a transpose made where it is
// asked for (a reshape where it only moves dimensions of size 1). So the transposes around one
// convolution meet those around the next and cancel. A value may also carry a view ({ tensor,
// view }: the file's value is reshape(tensor, view), each of its dimensions a run of the tensor's),
// where a reshape would merge dimensions in front of the batch with it, which a GradWeaver shape
// cannot ([sequence, batch, features] to [sequence * batch, features], as PyTorch's attention
// does sequence first): products along the last axis and the element-wise ops keep it, and the
// reshape back ends it.

/** The ops that compute element by element: any layout of their operands, the result's the same. */
export const LAYOUT_FREE = new Set([
    "Add", "Sub", "Mul", "Div", "Pow", "Mod", "Max", "Min", "Sum", "Mean", "Neg", "Abs", "Sqrt", "Reciprocal",
    "Exp", "Log", "Sin", "Cos", "Tanh", "Erf", "Floor", "Ceil", "Round", "Sign", "Relu", "Sigmoid", "Softplus",
    "Softsign", "Mish", "Elu", "Selu", "LeakyRelu", "PRelu", "HardSigmoid", "HardSwish", "Gelu", "Equal",
    "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Not", "And", "Or", "Xor", "IsNaN", "IsInf", "Where",
    "Cast", "Clip", "Identity", "Dropout"
]);

import { batchFactor, isBatch } from "../../../core/graph/batch.js";

const range = (count) => Array.from({ "length": count }, (_, index) => index);

/** The permutations of an image of `rank` axes channels first (the file's) from channels last (ours), and back. */
export const toFirst = (rank) => [0, rank - 1, ...range(rank - 2).map((axis) => axis + 1)];
export const toLast = (rank) => [0, ...range(rank - 2).map((axis) => axis + 2), 1];

/** The permutation that undoes `perm`. */
export const inverse = (perm) => range(perm.length).map((axis) => perm.indexOf(axis));

const same = (a, b) => a.length === b.length && a.every((axis, index) => axis === b[index]);

/** The shape of a record as the file has it. */
export function fileShape(record) {
    if (record.kind === "tensor" && record.view) {
        return record.view;
    }
    if (record.kind === "tensor") {
        return record.perm ? record.perm.map((axis) => record.tensor.shape[axis]) : record.tensor.shape;
    }
    return record.kind === "weight" ? record.permutation.map((axis) => record.dims[axis]) : record.shape;
}

/**
 * x transposed by `perm` through `pass` (which folds transposes that meet), or reshaped where the
 * dimensions it moves are all of size 1 (their order then does not matter).
 */
export function moved(pass, x, perm) {
    const kept = perm.filter((axis) => x.shape[axis] !== 1);
    if (kept.every((axis, index) => index === 0 || axis > kept[index - 1]) && x.node.op !== "transpose") {
        return same(perm, range(perm.length)) ? x : pass.ops.reshape(x, perm.map((axis) => x.shape[axis]));
    }
    return pass.transpose(x, perm);
}

/**
 * The inputs of an element-wise node in the layout of its permuted ones, where they share one:
 * { inputs, perm }, each operand of the file's layout moved to it (a lower rank first made full,
 * as broadcasting aligns it); null where none is permuted, or they differ.
 */
export function throughLayout(pass, inputs) {
    if (inputs.some((record) => record?.kind === "tensor" && record.view)) {
        return throughView(pass, inputs);
    }
    const permuted = inputs.filter((record) => record?.kind === "tensor" && record.perm);
    if (permuted.length === 0) {
        return null;
    }
    const { perm } = permuted[0];
    if (!permuted.every((record) => same(record.perm, perm))) {
        return null;
    }
    const rank = perm.length;
    const back = inverse(perm);
    const moves = inputs.map((record) => {
        if (record === null || record === undefined) {
            return record;
        }
        if (record.kind === "tensor" && record.perm) {
            return { "kind": "tensor", "tensor": record.tensor };
        }
        const shape = fileShape(record);
        if (shape.length > rank) {
            return undefined;
        }
        if (shape.every((size) => size === 1) && record.kind === "constant") {
            return record;
        }
        const full = [...new Array(rank - shape.length).fill(1), ...shape];
        const tensor = pass.tensor(record);
        return { "kind": "tensor", "tensor": moved(pass, full.length === shape.length ? tensor : pass.ops.reshape(tensor, full), back) };
    });
    return moves.includes(undefined) ? null : { "inputs": moves, perm };
}

// The runs of `source`'s dimensions whose products are `target`'s, in order ([start, end) each),
// each as short as it can be but the last; null where `target` is no such grouping.
function runsOf(source, target) {
    const factor = (size) => (isBatch(size) ? { "batch": true, "count": batchFactor(size) } : { "batch": false, "count": size });
    const runs = [];
    let at = 0;
    for (const [index, size] of target.entries()) {
        const wanted = factor(size);
        const start = at;
        let [batch, count] = [false, 1];
        const done = () => batch === wanted.batch && count === wanted.count;
        while (at < source.length && !(at > start && done() && index < target.length - 1)) {
            const each = factor(source[at]);
            if (each.batch && batch) {
                return null;
            }
            [batch, count] = [batch || each.batch, count * each.count];
            at++;
        }
        if (!done() || at === start) {
            return null;
        }
        runs.push([start, at]);
    }
    return at === source.length ? runs : null;
}

/**
 * `x` reshaped to `target`, or where that would merge dimensions in front of the batch with it, a
 * view: x with only the merges the batch allows done, and `target` as its view. The record.
 */
export function reshaped(ops, x, target) {
    const runs = runsOf(x.shape, target);
    const crossing = (start, end) => x.shape.slice(start, end).findIndex(isBatch) > 0;
    if (runs === null || !runs.some(([start, end]) => crossing(start, end))) {
        return { "kind": "tensor", "tensor": ops.reshape(x, target) };
    }
    const shape = runs.flatMap(([start, end], index) => (crossing(start, end) ? x.shape.slice(start, end) : [target[index]]));
    return { "kind": "tensor", "tensor": ops.reshape(x, shape), "view": target };
}

// The inputs of an element-wise node in the tensor of its operands with a view, where they share
// one: { inputs, view }, another operand a scalar or of the view's last dimension alone (a bias),
// which broadcasts on the tensor as on the view; null otherwise.
function throughView(pass, inputs) {
    const viewed = inputs.filter((record) => record?.kind === "tensor" && record.view);
    const [{ view, tensor }] = viewed;
    const sameView = (record) => record.view.length === view.length && record.view.every((size, axis) => size === view[axis])
        && record.tensor.shape.length === tensor.shape.length && record.tensor.shape.every((size, axis) => size === tensor.shape[axis]);
    if (!viewed.every(sameView) || tensor.shape.at(-1) !== view.at(-1)) {
        return null;
    }
    const moves = inputs.map((record) => {
        if (record === null || record === undefined || record.kind === "tensor" && record.view) {
            return record && (record.view ? { "kind": "tensor", "tensor": record.tensor } : record);
        }
        const shape = fileShape(record);
        if (shape.length > view.length || shape.slice(0, -1).some((size) => size !== 1)) {
            return undefined;
        }
        return shape.length <= 1 ? record : { "kind": "tensor", "tensor": pass.ops.reshape(pass.tensor(record), shape.slice(-1)) };
    });
    return moves.includes(undefined) ? null : { "inputs": moves, view };
}

/** The perm left when the file's axes `removed` of a permuted value are reduced away. */
export function dropAxes(perm, removed) {
    const gone = removed.map((axis) => perm[axis]);
    const renumbered = (axis) => axis - gone.filter((each) => each < axis).length;
    return range(perm.length).filter((axis) => !removed.includes(axis)).map((axis) => renumbered(perm[axis]));
}

/**
 * The image inputs of a file: those a convolution, a pool or a batch normalization reads through
 * element-wise ops alone. `{ channels: "last" }` makes them channels last.
 */
export function imageInputs(nodes, inputNames) {
    const producers = new Map(nodes.flatMap((node) => node.outputs.map((name) => [name, node])));
    const images = new Set();
    const spatial = new Set(["Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "BatchNormalization"]);
    for (const node of nodes.filter((each) => spatial.has(each.op))) {
        let name = node.inputs[0];
        for (let steps = 0; steps < nodes.length && !inputNames.has(name); steps++) {
            const producer = producers.get(name);
            if (producer === undefined || !(LAYOUT_FREE.has(producer.op) || spatial.has(producer.op))) {
                break;
            }
            name = producer.inputs[0];
        }
        if (inputNames.has(name)) {
            images.add(name);
        }
    }
    return images;
}

/**
 * `value` with `pads` (interleaved, [before, after] per axis from the axis `first` on: 1 for a
 * channels-last image's spatial axes) of `fill` around it, which may be an infinity or NaN (the
 * pad op takes finite values): blocks of it joined to each side.
 */
export function paddedBy(ops, value, pads, fill, first = 1) {
    return pads.reduce((x, size, index) => {
        if (size === 0) {
            return x;
        }
        const axis = Math.floor(index / 2) + first;
        const block = ops.broadcastTo(ops.constant(fill, [], x.dtype), x.shape.map((each, at) => (at === axis ? size : each)));
        return ops.concat(index % 2 === 0 ? [block, x] : [x, block], axis);
    }, value);
}
