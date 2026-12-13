// ONNX's Einsum, for the products that are a matmul after transposes ("bhqd,bhkd->bhqk"): of two
// operands, the letters of both and of the result are batches, of both alone summed, of one and the
// result its rows or columns; each operand moved to [batches, rows, sums] and [batches, sums,
// columns], made three-dimensional, multiplied, and the result moved to the equation's order. One
// operand: a transpose, its letters missing from the result summed. "..." stands for the axes the
// letters leave. A letter twice in one operand (a diagonal) and more than two operands are refused.
// Trilu beside it: the upper or lower triangle of the last two axes, by a constant mask. And
// Attention (opset 23) as our attention op: [batch, heads, steps, size] (or three dimensions with
// q_num_heads) moved to ours, [batch, steps, heads, size], and back; a boolean mask, causal or
// not, its scale (the query multiplied by it, since ours scales nothing); a step whose every position is masked gets equal weights
// here and none in ONNX's. Past keys and values, softcap, a float mask and grouped heads are refused.

import { batchFactor, batchTimes, isBatch } from "../../../../core/graph/batch.js";

// The product of sizes that may hold the batch: a number, or a multiple of it.
function merged(sizes) {
    const batch = sizes.find(isBatch);
    const rest = sizes.filter((size) => !isBatch(size)).reduce((product, size) => product * size, 1);
    return batch === undefined ? rest : batchTimes(batchFactor(batch) * rest);
}

// The equation's terms as lists of letters, "..." made letters of their own for each operand's rank.
function termsOf(equation, ranks, ctx) {
    const [left, given] = equation.replaceAll(" ", "").split("->");
    const inputs = left.split(",");
    const spare = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"].filter((letter) => !equation.includes(letter));
    const widest = Math.max(0, ...inputs.map((term, index) => (term.includes("...") ? ranks[index] - term.replace("...", "").length : 0)));
    const ellipsis = spare.slice(0, widest);
    const expand = (term, rank) => {
        const parts = term.split("...");
        return parts.length === 1 ? [...term] : [...parts[0], ...ellipsis.slice(widest - (rank - parts[0].length - parts[1].length)), ...parts[1]];
    };
    const terms = inputs.map((term, index) => expand(term, ranks[index]));
    if (terms.some((term) => new Set(term).size !== term.length)) {
        throw ctx.fail(`takes a diagonal ("${equation}"), where products after transposes are read`);
    }
    // Without "->", the letters that appear once, in order, with "..." first.
    const output = given === undefined
        ? [...ellipsis, ...[...new Set(terms.flat())].filter((letter) => !ellipsis.includes(letter) && terms.flat().filter((each) => each === letter).length === 1).sort()]
        : expand(given, given.replace("...", "").length + (given.includes("...") ? widest : 0));
    return { terms, output };
}

function einsum(ctx) {
    const { ops } = ctx;
    if (ctx.count > 2) {
        throw ctx.fail("multiplies more than two operands");
    }
    const operands = Array.from({ "length": ctx.count }, (_, index) => ctx.tensor(index));
    const { terms, output } = termsOf(ctx.attr("equation"), operands.map((operand) => operand.shape.length), ctx);
    const sizeOf = new Map(terms.flatMap((term, index) => term.map((letter, axis) => [letter, operands[index].shape[axis]])));
    const moved = (x, from, to) => ctx.transpose(x, to.map((letter) => from.indexOf(letter)));
    if (operands.length === 1) {
        const [term] = terms;
        const summed = term.filter((letter) => !output.includes(letter));
        const reduced = summed.length === 0 ? operands[0] : ops.reduceSum(operands[0], summed.map((letter) => term.indexOf(letter)), false);
        return moved(reduced, term.filter((letter) => output.includes(letter)), output);
    }
    const [a, b] = terms;
    const batches = output.filter((letter) => a.includes(letter) && b.includes(letter));
    const sums = a.filter((letter) => b.includes(letter) && !output.includes(letter));
    const rows = a.filter((letter) => !b.includes(letter));
    const columns = b.filter((letter) => !a.includes(letter));
    if ([...rows, ...columns].some((letter) => !output.includes(letter))) {
        throw ctx.fail(`sums a letter of one operand alone ("${ctx.attr("equation")}")`);
    }
    const sizes = (letters) => letters.map((letter) => sizeOf.get(letter));
    const left = ops.reshape(moved(operands[0], a, [...batches, ...rows, ...sums]), [...(batches.length ? [merged(sizes(batches))] : []), merged(sizes(rows)), merged(sizes(sums))]);
    const right = ops.reshape(moved(operands[1], b, [...batches, ...sums, ...columns]), [...(batches.length ? [merged(sizes(batches))] : []), merged(sizes(sums)), merged(sizes(columns))]);
    const product = ops.reshape(ops.matmul(left, right), sizes([...batches, ...rows, ...columns]));
    return moved(product, [...batches, ...rows, ...columns], output);
}

// The triangle of the last two axes at and above (upper, the default) or below the k-th diagonal.
function trilu(ctx) {
    const { ops } = ctx;
    const x = ctx.tensor(0);
    const [rows, columns] = x.shape.slice(-2);
    const k = ctx.has(1) ? ctx.known(1, "diagonal")[0] : 0;
    const upper = ctx.attr("upper", 1);
    const mask = Array.from({ "length": rows * columns }, (_, index) => {
        const [row, column] = [Math.floor(index / columns), index % columns];
        return Number(upper ? column - row >= k : column - row <= k);
    });
    return ops.select(ops.constant(mask, [rows, columns], "bool"), x, ops.cast(ops.constant(0, [], "float32"), x.dtype));
}

function attention(ctx) {
    const { ops } = ctx;
    const refused = [[ctx.has(4) || ctx.has(5), "past keys and values"], [ctx.attr("softcap", 0) !== 0, "a softcap"], [ctx.node.outputs.slice(1).some((name) => name !== ""), "its present keys, values or scores"]];
    const found = refused.find(([present]) => present);
    if (found) {
        throw ctx.fail(`gives ${found[1]}, which our attention lacks`);
    }
    // [batch, heads, steps, size] as ours: [batch, steps, heads, size].
    const ours = (index, heads) => {
        const x = ctx.tensor(index);
        return x.shape.length === 3 ? ops.reshape(x, [x.shape[0], x.shape[1], heads, x.shape[2] / heads]) : ctx.transpose(x, [0, 2, 1, 3]);
    };
    const [q, k, v] = [ours(0, ctx.attr("q_num_heads", 0)), ours(1, ctx.attr("kv_num_heads", 0)), ours(2, ctx.attr("kv_num_heads", 0))];
    if (q.shape[2] !== k.shape[2]) {
        throw ctx.fail("groups its heads (fewer for keys and values), which our attention lacks");
    }
    let mask = null;
    if (ctx.has(3)) {
        mask = ctx.tensor(3);
        if (mask.dtype !== "bool") {
            throw ctx.fail("adds a float mask to the scores, where a boolean one is read");
        }
    }
    // Ours scales nothing (the layers scale the query): ONNX's scale, 1 / sqrt(size) by default.
    const query = ops.mul(q, ctx.attr("scale", null) ?? 1 / Math.sqrt(q.shape[3]));
    const result = ops.attention(query, k, v, mask, Boolean(ctx.attr("is_causal", 0)));
    const input = ctx.tensor(0);
    return input.shape.length === 3 ? ops.reshape(result, [result.shape[0], result.shape[1], result.shape[2] * result.shape[3]]) : ctx.transpose(result, [0, 2, 1, 3]);
}

export const EINSUM = { "Einsum": einsum, "Trilu": trilu, "Attention": attention };
