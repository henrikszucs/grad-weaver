// ONNX's Einsum as our einsum (ops/definitions/composite/einsum.js): the products that are a matmul
// after transposes ("bhqd,bhkd->bhqk"), of one operand or two, "..." too; the op refuses by name
// what it does not compute (a diagonal, a letter of one operand alone summed beside a second, sizes
// that differ, more than two operands). Trilu beside it: the upper or lower triangle of the last two
// axes, by a constant mask. And Attention (opset 23) as our attention op: [batch, heads, steps,
// size] (or three dimensions with q_num_heads) moved to ours, [batch, steps, heads, size], and back;
// a boolean mask, causal or not, its scale (the query multiplied by it, since ours scales nothing);
// a step whose every position is masked gets equal weights here and none in ONNX's. Past keys and
// values, softcap, a float mask and grouped heads are refused.

// The equation and the operands as torch.einsum takes them.
const einsum = (ctx) => ctx.ops.einsum(ctx.attr("equation"), ...Array.from({ "length": ctx.count }, (_, index) => ctx.tensor(index)));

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
