// Attention as other tools write it into an ONNX file, read as our `attention` op where that op
// can be one (oneOp() of ops/definitions/composite/attention.js; a step keeps it whole where a
// kernel of its device pays for it): the MatMul of a Softmax over the last axis of a MatMul, all
// of four dimensions, [batch, heads, steps, size] times [batch, heads, size, positions], then the
// weights times [batch, heads, positions, size], as PyTorch's scaled_dot_product_attention is
// exported (Stable Diffusion's U-Net). The op's kernels do not make the table of steps x positions scores of
// every head, which the three nodes do. The scale: a product of the query and of the key with one
// number each, moved before the transposes that lay the heads out, so that those meet ours and
// go; or the scores times one number, or divided by one, which scales the query instead (within
// rounding of the file's). A mask added to the scores, and sequences whose heads are merged with
// the batch, are not read: such a file keeps its three nodes.

import { attentionSizes, oneOp } from "../../../../ops/definitions/composite/attention.js";

// Whether a value is one number that broadcasts to anything (a scale).
const isOne = (x) => x.shape.every((size) => size === 1);

/**
 * x transposed by `permutation`. A product of a transpose with one number is transposed before the
 * product, where the two transposes fold into one, or none: the same values.
 */
function transposed(ctx, x, permutation) {
    if (x.node.op === "mul") {
        const [a, b] = x.node.inputs;
        const [inner, scale] = isOne(b) ? [a, b] : [b, a];
        if (isOne(scale) && inner.node.op === "transpose" && inner.shape.length === permutation.length) {
            return ctx.ops.mul(ctx.transpose(inner, permutation), scale);
        }
    }
    return ctx.transpose(x, permutation);
}

// The scores of a softmax as { product, scale }: the product of query and key, and what the
// query is scaled by for the same scores ((query) => query where nothing scales them).
function scoresOf(ctx, scores) {
    const { op, inputs } = scores.node;
    if (op === "mul" || op === "div") {
        const [a, b] = inputs;
        if (isOne(b) && b.node.op === "constant") {
            return { "product": a, "scale": (query) => ctx.ops[op](query, b) };
        }
        if (op === "mul" && isOne(a) && a.node.op === "constant") {
            return { "product": b, "scale": (query) => ctx.ops.mul(query, a) };
        }
    }
    return { "product": scores, "scale": (query) => query };
}

/**
 * The product of `weights` and `values` (a MatMul's operands, as values of the graph) as our
 * attention, [batch, heads, steps, size] as the product is, or null where they are not attention
 * written out, or where our op would be run as its parts anyway. `shared` says that another node
 * reads the weights too, which then have to be made whatever this node does.
 */
export function attentionOfProduct(ctx, weights, values, shared) {
    if (shared || weights.shape.length !== 4 || values.shape.length !== 4 || weights.node.op !== "softmax" || ![3, -1].includes(weights.node.attrs.axis)) {
        return null;
    }
    const { product, scale } = scoresOf(ctx, weights.node.inputs[0]);
    if (product.node.op !== "matmul" || product.node.inputs.some((input) => input.shape.length !== 4 || input.dtype !== values.dtype)) {
        return null;
    }
    const [queries, keys] = product.node.inputs;
    // As the product would be read: [batch, steps, heads, size] and [batch, positions, heads, size].
    const shapes = [[0, 2, 1, 3], [0, 3, 1, 2], [0, 2, 1, 3]].map((axes, index) => axes.map((axis) => [queries, keys, values][index].shape[axis]));
    try {
        attentionSizes("attention", ...shapes, []);
    } catch {
        return null;
    }
    if (!oneOp(values.dtype, ...shapes)) {
        return null;
    }
    const query = scale(transposed(ctx, queries, [0, 2, 1, 3]));
    const result = ctx.ops.attention(query, transposed(ctx, keys, [0, 3, 1, 2]), transposed(ctx, values, [0, 2, 1, 3]));
    return ctx.transpose(result, [0, 2, 1, 3]);
}
