// How the tensors of a file become the values of a weight, for importWeights() of a safetensors file
// (index.js): each conversion names the keys it reads, the shapes they must have for a weight of
// a given shape, and the values it makes of them. as() takes a tensor as it is; the others
// rearrange PyTorch's (pytorch.js).

import { dequantizeValues } from "../quantize.js";

/** The key of `name` in the module at `prefix`: "<prefix>.<name>", or `name` at the root (""). */
export const at = (prefix, name) => (prefix === "" ? name : `${prefix}.${name}`);

/**
 * The parts of a name split at "/" ("backbone/dense_1/kernel"), as { head, rest }: `head` the prefix
 * that `names` (layer name -> prefix of its keys) gives for the longest leading part of them that it
 * names, at most `most` parts ("backbone/dense_1", else "backbone": the layers of a model that a
 * Nested layer holds, named under it), and `rest` the parts after it; or head null and every part.
 */
export function namedHead(name, names, most) {
    const parts = name.split("/");
    for (let count = Math.min(most, parts.length); count > 0; count--) {
        const leading = parts.slice(0, count).join("/");
        if (Object.hasOwn(names, leading)) {
            return { "head": names[leading], "rest": parts.slice(count) };
        }
    }
    return { "head": null, "rest": parts };
}

/**
 * The module of a layer's weights in PyTorch's layouts, for its `prefix`: what `names` gives (for it,
 * or for a Nested layer that holds it, namedHead()), followed by the rest; else the prefix with "."
 * for each "/", as the module of a model nested in another is a submodule of the other's.
 */
export function moduleOf(prefix, names) {
    const { head, rest } = namedHead(prefix, names, Infinity);
    return head === null ? rest.join(".") : rest.reduce(at, head);
}

/**
 * Values of a tensor of `shape` with its axes in another order: axis i of the result is axis
 * order[i] of the tensor. In the typed array of the values.
 */
export function permute(values, shape, order) {
    const strides = shape.map((_, axis) => shape.slice(axis + 1).reduce((product, length) => product * length, 1));
    const lengths = order.map((axis) => shape[axis]);
    const steps = order.map((axis) => strides[axis]);
    const result = new values.constructor(values.length);
    const index = lengths.map(() => 0);
    let from = 0;
    for (let to = 0; to < result.length; to++) {
        result[to] = values[from];
        // The next index of the result, and where it is in the tensor.
        for (let axis = lengths.length - 1; axis >= 0; axis--) {
            index[axis]++;
            from += steps[axis];
            if (index[axis] < lengths[axis]) {
                break;
            }
            from -= steps[axis] * lengths[axis];
            index[axis] = 0;
        }
    }
    return result;
}

// A conversion: { keys, expected(shape) -> the shape of each key's tensor for a weight of
// `shape`, values(tensors, shape) -> { values, dtype } }; tensors are { values, dtype } in the
// order of keys. It may have fits(found, needed), where a tensor's shape may differ from the
// expected one (default: the same), and needs(needed), that shape in words for the message.

/** The tensor `key` as it is. */
export const as = (key) => ({ "keys": [key], "expected": (shape) => [shape], "values": ([tensor]) => tensor });

// A shape without its axes of 1, which do not move a value.
const withoutOnes = (shape) => shape.filter((length) => length !== 1);

/**
 * The tensor `key` as it is, of the weight's shape or that with axes of 1 among it: a parameter
 * of no module, held to broadcast (ConvNeXt's layer scale [dim, 1, 1], ViT's class token
 * [1, 1, dim]), for a weight [dim].
 */
export const squeezed = (key) => ({
    "keys": [key],
    "expected": (shape) => [shape],
    "fits": (found, needed) => withoutOnes(found).join() === withoutOnes(needed).join(),
    "needs": (needed) => `[${needed.join(", ")}] (axes of 1 aside)`,
    "values": ([tensor]) => tensor
});

/**
 * The first rows of the tensor `key`, a table of at least as many rows of the weight's width: a
 * published model's positions (GPT-2's 1024, BERT's 512) for a model of fewer steps; also of a
 * parameter of them with axes of 1 before them (ViT's [1, positions, dim]).
 */
export const firstRows = (key) => ({
    "keys": [key],
    "expected": (shape) => [shape],
    "fits": (found, needed) => {
        const own = found.length > needed.length && found.slice(0, found.length - needed.length).every((length) => length === 1) ? found.slice(found.length - needed.length) : found;
        return own.length === needed.length && own[0] >= needed[0] && own.slice(1).every((length, axis) => length === needed[axis + 1]);
    },
    "needs": (needed) => `[${needed[0]} or more, ${needed.slice(1).join(", ")}]`,
    "values": ([tensor], shape) => ({ "values": tensor.values.subarray(0, shape.reduce((product, length) => product * length, 1)), "dtype": tensor.dtype })
});

/** A weight the file holds as codes and a scale per channel (a quantized export). */
export const dequantized = (codes, scale) => ({
    "keys": [codes, scale],
    "expected": (shape) => [shape, [shape.at(-1)]],
    "values": ([held, scales]) => ({ "values": dequantizeValues(held.values, scales.values, "float64"), "dtype": "float64" })
});

/**
 * A kernel as PyTorch holds it, [out, in, ...size], as ours, [...size, in, out]: a Linear's
 * weight transposed, and a convolution's (of any kind) with its size first.
 */
export const kernel = (key) => {
    const orderOf = (rank) => [...Array.from({ "length": rank - 2 }, (_, axis) => axis + 2), 1, 0];
    // Axis `axis` of the tensor is axis order.indexOf(axis) of the weight.
    const sourceOf = (shape) => orderOf(shape.length).map((_, axis) => shape[orderOf(shape.length).indexOf(axis)]);
    return {
        "keys": [key],
        "expected": (shape) => [shape.length < 2 ? shape : sourceOf(shape)],
        "values": ([tensor], shape) => ({ "values": permute(tensor.values, sourceOf(shape), orderOf(shape.length)), "dtype": tensor.dtype })
    };
};

/** Rows of a matrix [count, columns] in another order: row block i of the result is blocks[i]. */
function reorder(values, columns, width, blocks) {
    const result = new values.constructor(values.length);
    blocks.forEach((block, index) => result.set(values.subarray(block * width * columns, (block + 1) * width * columns), index * width * columns));
    return result;
}

/**
 * A matrix [in, parts.length · width] made of row blocks of a tensor [blocks · width, in]: block
 * parts[i] gives columns i · width onward, transposed. A recurrent layer's gates in our order, or
 * one projection of attention (parts [i] of three).
 */
export const blocks = (key, count, parts) => ({
    "keys": [key],
    "expected": ([inputs, width]) => [[count * width / parts.length, inputs]],
    "values": ([tensor], [inputs, width]) => {
        const rows = reorder(tensor.values, inputs, width / parts.length, parts);
        return { "values": permute(rows.subarray(0, width * inputs), [width, inputs], [1, 0]), "dtype": tensor.dtype };
    }
});

/**
 * Columns part · width onward of a matrix [in, count · width], as they are: one projection of
 * GPT-2's joined attention (`c_attn`, a Conv1D [E, 3 · E], the query's, key's and value's side by
 * side), for a kernel [in, width].
 */
export const columnBlock = (key, count, part) => ({
    "keys": [key],
    "expected": ([inputs, width]) => [[inputs, count * width]],
    "values": ([tensor], [inputs, width]) => {
        const result = new tensor.values.constructor(inputs * width);
        for (let row = 0; row < inputs; row++) {
            result.set(tensor.values.subarray((row * count + part) * width, (row * count + part + 1) * width), row * width);
        }
        return { "values": result, "dtype": tensor.dtype };
    }
});

/** A vector [parts.length · width] of blocks of a tensor [count · width]: block parts[i] first. */
export const vectorBlocks = (key, count, parts) => ({
    "keys": [key],
    "expected": ([width]) => [[count * width / parts.length]],
    "values": ([tensor], [width]) => ({ "values": reorder(tensor.values, 1, width / parts.length, parts).slice(0, width), "dtype": tensor.dtype })
});

/** The sum of two tensors of the weight's shape (an LSTM's two biases), rounded once, from float64. */
export const summed = (first, second) => ({
    "keys": [first, second],
    "expected": (shape) => [shape, shape],
    "values": ([a, b]) => ({ "values": Float64Array.from(a.values, (value, index) => value + b.values[index]), "dtype": "float64" })
});

/**
 * Rows of the weight from conversions of their own, each of shape `shape.slice(1)` (a GRU's two
 * biases, [2, width]).
 */
export const stacked = (rows) => ({
    "keys": rows.flatMap(({ keys }) => keys),
    "expected": (shape) => rows.flatMap((row) => row.expected(shape.slice(1))),
    "values": (tensors, shape) => {
        const parts = [];
        let next = 0;
        for (const row of rows) {
            parts.push(row.values(tensors.slice(next, next + row.keys.length), shape.slice(1)));
            next += row.keys.length;
        }
        const values = new Float64Array(parts.reduce((sum, part) => sum + part.values.length, 0));
        let at = 0;
        for (const part of parts) {
            values.set(part.values, at);
            at += part.values.length;
        }
        return { values, "dtype": "float64" };
    }
});
