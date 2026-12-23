// The cells of the recurrent layers, LSTM's and GRU's, and the loop over a sequence's steps that
// runs one: what the layers emit unrolled (src/layers/recurrent/) and what the ops of a whole
// sequence decompose into (recurrent.js), the same ops in the same order, so that an op computes
// what the layer computed unrolled, bit for bit. A cell takes the input's part of every gate,
// [batch, gates * units], and the states before it, null for zeros (at the first step, where it
// skips what zeros would add), and gives the states after it; the first is its output. Gates in
// Keras's order (LSTM: input, forget, candidate, output; GRU: update, reset, candidate).

// The activations the ops of a whole sequence take, by name: the built-in ones that are one op of
// the op builder each (gw.activations), so that an op's decomposition emits what a layer emits,
// in every dtype. leakyRelu (arithmetic with a number) and softmax (over an axis) are left to the
// layers unrolled.
export const SEQUENCE_ACTIVATIONS = Object.freeze([
    "linear", "relu", "sigmoid", "tanh", "gelu", "geluExact", "silu", "elu", "selu", "softplus", "softsign", "hardSigmoid", "hardSilu", "mish", "exp"
]);

// The dtypes of the values the ops of a whole sequence take: the native floats and bfloat16.
export const SEQUENCE_DTYPES = Object.freeze(["float16", "bfloat16", "float32", "float64"]);

/**
 * True where a layer's sequence can be one op: values of `dtype` (SEQUENCE_DTYPES), and its
 * activations' names (or null, for a function of one's own) both SEQUENCE_ACTIVATIONS.
 */
export function sequenceTakes(dtype, activation, recurrentActivation) {
    return SEQUENCE_DTYPES.includes(dtype) && SEQUENCE_ACTIVATIONS.includes(activation) && SEQUENCE_ACTIVATIONS.includes(recurrentActivation);
}

// a + b, where null stands for zeros.
export const plus = (ops, a, b) => (b === null ? a : ops.add(a, b));

// Part `index` of the gates' values [..., gates * units].
export const gate = (ops, value, index, units) => ops.slice(value, -1, index * units, units);

/**
 * An LSTM's step: [output, cell] after it, from the input's part `part` and [output, cell]
 * before it. `product(output)` is the output's product with the recurrent kernel; `activation`
 * and `recurrentActivation` are functions (x, ops) => value, the latter of the gates.
 */
export function lstmCell(ops, part, [output, cell], { units, activation, recurrentActivation, product }) {
    const sum = output === null ? part : ops.add(part, product(output));
    const input = recurrentActivation(gate(ops, sum, 0, units), ops);
    const added = ops.mul(input, activation(gate(ops, sum, 2, units), ops));
    const kept = cell === null ? added : ops.add(ops.mul(recurrentActivation(gate(ops, sum, 1, units), ops), cell), added);
    const shown = recurrentActivation(gate(ops, sum, 3, units), ops);
    return [ops.mul(shown, activation(kept, ops)), kept];
}

/**
 * A GRU of resetAfter: the state's part of every gate with its bias, state · recurrent + bias (by
 * `product(state)`), the bias alone while the state is zero (null), or null for neither.
 */
export function gruInner(ops, state, bias, product) {
    const inner = state === null ? null : product(state);
    return bias === null ? inner : (inner === null ? bias : ops.add(inner, bias));
}

/**
 * The state after a GRU's step, from its update gate and candidate: update · state + (1 - update)
 * · candidate. `one` is the 1 (a number, or a constant of the state's dtype, which an op's own
 * arithmetic needs to keep bfloat16: see the op builder's numbers).
 */
export function gruMix(ops, update, state, candidate, one = 1) {
    const fresh = ops.mul(ops.sub(one, update), candidate);
    return state === null ? fresh : ops.add(ops.mul(update, state), fresh);
}

/**
 * A GRU's step with resetAfter (Keras's default, and PyTorch's GRU): [state] after it, from the
 * input's part `part`, the state before it and the state's part of every gate (gruInner()), which
 * the reset gate scales after the product.
 */
export function gruCell(ops, part, state, inner, { units, activation, recurrentActivation, one = 1 }) {
    const own = (index) => (inner === null ? null : gate(ops, inner, index, units));
    const update = recurrentActivation(plus(ops, gate(ops, part, 0, units), own(0)), ops);
    const scaled = inner === null ? null : ops.mul(recurrentActivation(plus(ops, gate(ops, part, 1, units), own(1)), ops), own(2));
    const candidate = activation(plus(ops, gate(ops, part, 2, units), scaled), ops);
    return [gruMix(ops, update, state, candidate, one)];
}

/**
 * Runs `cell(part, states, step)` over every step of `projected` ([batch, steps, gates * units]),
 * from the last step with `reverse`: the states after each step, by step ([step][state], each
 * [batch, units]), the first step read from `count` states of zeros (null). With `mask` ([batch,
 * steps] of bools, or null), a masked step keeps the states as they were, zeros at first.
 */
export function stepThrough(ops, projected, mask, { reverse, count, units, cell }) {
    const [batch, steps, width] = projected.shape;
    let zeros = null;
    const zero = () => (zeros ??= ops.broadcastTo(ops.constant(0, [], projected.dtype), [batch, units]));
    const after = new Array(steps);
    let states = new Array(count).fill(null);
    for (let read = 0; read < steps; read++) {
        const step = reverse ? steps - 1 - read : read;
        const part = ops.reshape(ops.slice(projected, 1, step, 1), [batch, width]);
        let next = cell(part, states, step);
        if (mask !== null) {
            const kept = ops.reshape(ops.slice(mask, 1, step, 1), [batch, 1]);
            next = next.map((state, index) => ops.select(kept, state, states[index] ?? zero()));
        }
        states = next;
        after[step] = next;
    }
    return after;
}
