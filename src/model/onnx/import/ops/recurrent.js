// ONNX's LSTM, GRU and RNN, unrolled over the sequence's fixed length into our ops, as the
// recurrent layers' decompositions are: the input's projection for every step at once ([steps,
// batch, input] by W, laid out [input, gates * hidden] once, as its variable is made), then step
// after step the hidden state's by R, the gates in ONNX's order (LSTM: input, output, forget, cell;
// GRU: update, reset, hidden, with linear_before_reset as PyTorch writes it, or not), forward,
// reverse or both. Y [steps, directions, batch, hidden] (layout 1: [batch, steps, ...]), Y_h and
// Y_c [directions, batch, hidden]. The default activations only; peepholes, clip,
// input_forget and sequences of other lengths than the input's are refused by name.

import { isBatch } from "../../../../core/graph/batch.js";

const GATES = { "LSTM": 4, "GRU": 3, "RNN": 1 };
const DEFAULTS = { "LSTM": ["Sigmoid", "Tanh", "Tanh"], "GRU": ["Sigmoid", "Tanh"], "RNN": ["Tanh"] };

// The sequence lengths, which must all be the input's: a constant, or one broadcast to the batch.
function requireWholeSequences(ctx, steps) {
    if (!ctx.has(4)) {
        return;
    }
    const record = ctx.record(4);
    const node = record.kind === "tensor" ? record.tensor.node : null;
    const source = node?.op === "broadcastTo" || node?.op === "cast" ? node.inputs[0].node : node;
    const lengths = record.kind === "constant" ? record.values : source?.op === "constant" ? [...source.attrs.value] : null;
    if (lengths === null || lengths.some((length) => length !== steps)) {
        throw ctx.fail(`gives sequence lengths${lengths ? ` (${lengths.join(", ")})` : " computed when the model runs"} other than the input's ${steps} steps`);
    }
}

function recurrent(kind) {
    return (ctx) => {
        const { ops } = ctx;
        const count = GATES[kind];
        const activations = ctx.attr("activations", null);
        const refused = [[ctx.attr("clip", null) !== null, "clips its cells (clip)"], [ctx.attr("input_forget", 0), "couples its input and forget gates (input_forget)"],
            [kind === "LSTM" && ctx.has(7), "has peepholes"], [activations !== null && activations.some((name, index) => name !== DEFAULTS[kind][index % DEFAULTS[kind].length]), `takes the activations ${activations?.join(", ")}`]];
        const found = refused.find(([present]) => present);
        if (found) {
            throw ctx.fail(`${found[1]}, which is not read`);
        }
        const hidden = ctx.attr("hidden_size");
        const direction = ctx.attr("direction", "forward");
        const layout = ctx.attr("layout", 0);
        const x = layout ? ctx.transpose(ctx.tensor(0), [1, 0, 2]) : ctx.tensor(0);
        const [steps, batch, width] = x.shape;
        if (isBatch(steps)) {
            throw ctx.fail("runs over the batch as its steps (its input's first dimension is the batch)");
        }
        requireWholeSequences(ctx, steps);
        const size = count * hidden;
        const [w, r] = [ctx.laidOut(1, [0, 2, 1]), ctx.laidOut(2, [0, 2, 1])];
        const bias = ctx.has(3) ? ctx.tensor(3) : null;
        const zeros = ops.broadcastTo(ops.constant(0, [], x.dtype), [batch, hidden]);
        // A direction's initial state: of [directions, batch, hidden], or with `layout` 1 of
        // [batch, directions, hidden].
        const initial = (index, d) => (ctx.has(index) ? ops.reshape(ops.slice(ctx.tensor(index), layout ? 1 : 0, d, 1), [batch, hidden]) : zeros);
        const gate = (value, index) => ops.slice(value, 1, index * hidden, hidden);
        const reversed = direction === "reverse" ? [true] : direction === "bidirectional" ? [false, true] : [false];
        const results = reversed.map((backwards, d) => {
            const wd = ops.reshape(ops.slice(w, 0, d, 1), [width, size]);
            const rd = ops.reshape(ops.slice(r, 0, d, 1), [hidden, size]);
            const biases = bias === null ? null : [0, 1].map((half) => ops.reshape(ops.slice(ops.slice(bias, 0, d, 1), 1, half * size, size), [size]));
            // ONNX's two biases are added together but for GRU's hidden gate before the reset.
            let projected = ops.matmul(x, wd);
            if (biases !== null) {
                projected = ops.add(projected, kind === "GRU" ? biases[0] : ops.add(biases[0], biases[1]));
            }
            let [h, c] = [initial(5, d), initial(6, d)];
            const outputs = new Array(steps);
            for (let at = 0; at < steps; at++) {
                const t = backwards ? steps - 1 - at : at;
                const xt = ops.reshape(ops.slice(projected, 0, t, 1), [batch, size]);
                if (kind === "LSTM") {
                    const gates = ops.add(xt, ops.matmul(h, rd));
                    c = ops.add(ops.mul(ops.sigmoid(gate(gates, 2)), c), ops.mul(ops.sigmoid(gate(gates, 0)), ops.tanh(gate(gates, 3))));
                    h = ops.mul(ops.sigmoid(gate(gates, 1)), ops.tanh(c));
                } else if (kind === "GRU") {
                    const recurrentPart = biases === null ? ops.matmul(h, rd) : ops.add(ops.matmul(h, rd), biases[1]);
                    const update = ops.sigmoid(ops.add(gate(xt, 0), gate(recurrentPart, 0)));
                    const reset = ops.sigmoid(ops.add(gate(xt, 1), gate(recurrentPart, 1)));
                    const candidate = ctx.attr("linear_before_reset", 0)
                        ? ops.tanh(ops.add(gate(xt, 2), ops.mul(reset, gate(recurrentPart, 2))))
                        : ops.tanh(ops.add(gate(xt, 2), resetHidden(ops, ops.mul(reset, h), rd, biases, hidden, size)));
                    h = ops.add(ops.mul(ops.sub(1, update), candidate), ops.mul(update, h));
                } else {
                    h = ops.tanh(ops.add(xt, ops.matmul(h, rd)));
                }
                outputs[t] = ops.reshape(h, [1, 1, batch, hidden]);
            }
            return { "y": steps === 1 ? outputs[0] : ops.concat(outputs, 0), h, c };
        });
        const join = (parts, axis) => (parts.length === 1 ? parts[0] : ops.concat(parts, axis));
        const y = join(results.map((each) => each.y), 1);
        const states = (name) => join(results.map((each) => ops.reshape(each[name], [1, batch, hidden])), 0);
        const [yh, yc] = [states("h"), kind === "LSTM" ? states("c") : null];
        return layout
            ? [ctx.transpose(y, [2, 0, 1, 3]), ctx.transpose(yh, [1, 0, 2]), yc && ctx.transpose(yc, [1, 0, 2])].filter(Boolean)
            : [y, yh, yc].filter(Boolean);
    };
}

// GRU's hidden gate without linear_before_reset: the reset state by R's hidden part, plus its bias.
function resetHidden(ops, state, rd, biases, hidden, size) {
    const product = ops.matmul(state, ops.slice(rd, 1, 2 * hidden, size - 2 * hidden));
    return biases === null ? product : ops.add(product, ops.slice(biases[1], 0, 2 * hidden, hidden));
}

export const RECURRENT = { "LSTM": recurrent("LSTM"), "GRU": recurrent("GRU"), "RNN": recurrent("RNN") };
