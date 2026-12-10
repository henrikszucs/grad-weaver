// The recurrent layers' equations as Keras writes them, in a direct float64 loop, for the tests of
// SimpleRNN, LSTM, GRU and Bidirectional; and an initializer that gives values as they are.

import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";

/** An initializer that gives `values`, for weights that a test chooses. */
export class Given extends gw.initializers.Initializer {
    constructor(values) {
        super();
        this.values = values;
    }

    initialize() {
        return this.values;
    }
}

const sigmoid = (value) => 1 / (1 + Math.exp(-value));

// `vector` [rows] times `matrix` [rows, columns], row by row.
function times(vector, matrix, columns) {
    const result = new Array(columns).fill(0);
    vector.forEach((value, row) => {
        for (let column = 0; column < columns; column++) {
            result[column] += value * matrix[row * columns + column];
        }
    });
    return result;
}

const GATES = { "simple": 1, "lstm": 4, "gru": 3, "gruBefore": 3 };

// The states after one step of `cell`, from the input's product with its bias (`projected`).
function step(cell, units, projected, [state, memory], recurrent, recurrentBias) {
    const width = GATES[cell] * units;
    const inner = times(state, recurrent, width);
    const part = (values, gate, unit) => values[gate * units + unit];
    if (cell === "simple") {
        return [projected.map((value, unit) => Math.tanh(value + inner[unit]))];
    }
    if (cell === "lstm") {
        const sum = projected.map((value, index) => value + inner[index]);
        const kept = memory.map((value, unit) => sigmoid(part(sum, 1, unit)) * value + sigmoid(part(sum, 0, unit)) * Math.tanh(part(sum, 2, unit)));
        return [kept.map((value, unit) => sigmoid(part(sum, 3, unit)) * Math.tanh(value)), kept];
    }
    if (cell === "gru") {
        // The reset gate applies after the state's product, which has a bias of its own.
        const own = inner.map((value, index) => value + (recurrentBias?.[index] ?? 0));
        return [state.map((value, unit) => {
            const update = sigmoid(part(projected, 0, unit) + part(own, 0, unit));
            const reset = sigmoid(part(projected, 1, unit) + part(own, 1, unit));
            return update * value + (1 - update) * Math.tanh(part(projected, 2, unit) + reset * part(own, 2, unit));
        })];
    }
    // GRU with resetAfter false: the reset gate scales the state before its product.
    const resets = state.map((value, unit) => sigmoid(part(projected, 1, unit) + part(inner, 1, unit)) * value);
    const candidateProduct = times(resets, recurrent, width);
    return [state.map((value, unit) => {
        const update = sigmoid(part(projected, 0, unit) + part(inner, 0, unit));
        return update * value + (1 - update) * Math.tanh(part(projected, 2, unit) + part(candidateProduct, 2, unit));
    })];
}

/**
 * Runs `cell` ("simple", "lstm", "gru", or "gruBefore" for a GRU without resetAfter) over the
 * sequences `x` ([batch, steps, features], flat), with the weights as the layer keeps them
 * (`bias` [2, 3 * units] for "gru"). `mask` is [batch, steps] (0: padding). Returns per sample
 * { outputs: [units] per step in the order read, states: [output, cell?] after the last }.
 * With `zeroMasked`, a masked step's output is zeros (Bidirectional's sequences).
 */
export function referenceRecurrent(cell, x, [batch, steps, features], units, { kernel, recurrent, bias = null, goBackwards = false, mask = null, zeroMasked = false }) {
    const width = GATES[cell] * units;
    const inputBias = bias === null ? new Array(width).fill(0) : bias.slice(0, width);
    const recurrentBias = cell === "gru" && bias !== null ? bias.slice(width) : null;
    return Array.from({ "length": batch }, (_, sample) => {
        let states = [new Array(units).fill(0), new Array(units).fill(0)];
        const outputs = [];
        for (let read = 0; read < steps; read++) {
            const at = sample * steps + (goBackwards ? steps - 1 - read : read);
            if (mask !== null && mask[at] === 0) {
                outputs.push(zeroMasked ? new Array(units).fill(0) : states[0]);
                continue;
            }
            const projected = times(x.slice(at * features, (at + 1) * features), kernel, width).map((value, index) => value + inputBias[index]);
            const next = step(cell, units, projected, states, recurrent, recurrentBias);
            states = [next[0], next[1] ?? states[1]];
            outputs.push(states[0]);
        }
        return { outputs, "states": cell === "lstm" ? states : [states[0]] };
    });
}

/** Normally distributed numbers from a seed, times `scale`. */
export function numbers(count, seed, scale = 0.5) {
    const random = new Random(seed, "recurrent");
    return Array.from({ "length": count }, () => random.normal() * scale);
}
