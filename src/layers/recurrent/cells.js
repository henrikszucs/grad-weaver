// The recurrent layers SimpleRNN, LSTM and GRU: each is the cell that the base class
// (recurrent.js) runs at every step, an LSTM's and a GRU's those of the ops of a whole sequence
// (ops/definitions/composite/recurrent-cells.js), which they emit where they can. Their weights are
// Keras's: a kernel [features, gates * units] for the input, a recurrent kernel [units, gates *
// units] for the state, and a bias, with the gates in Keras's order (LSTM: input, forget,
// candidate, output; GRU: update, reset, candidate).

import { nameOf, resolve as resolveActivation } from "../../activations/index.js";
import { Initializer } from "../../initializers/index.js";
import { gate, gruCell, gruInner, gruMix, lstmCell, plus, sequenceTakes } from "../../ops/definitions/composite/recurrent-cells.js";
import { requireBoolean } from "../options.js";
import { Recurrent } from "./recurrent.js";

// The names of a layer's activations, which the ops of a whole sequence take, if it can be one:
// the input's part `projected` in a dtype they take, its activations ones they know
// (sequenceTakes()), and the state's `weights` of projected's dtype, as the ops take them. Of
// another (a sequence of float64 into weights of float32, as a model in compile's float64 is
// built before its plan), the layer is unrolled, its products promoting as they did.
// [activation, recurrentActivation], or null.
function sequenceNames(layer, projected, ...weights) {
    const names = [nameOf(layer.activation), nameOf(layer.recurrentActivation)];
    return weights.every((weight) => weight.dtype === projected.dtype) && sequenceTakes(projected.dtype, ...names) ? names : null;
}

/**
 * The simplest recurrent layer: each step's state is activation(input · kernel + bias + state
 * before · recurrent kernel), and it is the step's output.
 */
export class SimpleRNN extends Recurrent {
    static typeName = "simpleRnn";
    static className = "SimpleRNN";
    static options = [];
    static gates = 1;
    static states = 1;

    step(ops, part, [state], weights) {
        return [this.activation(state === null ? part : ops.add(part, ops.matmul(state, weights.recurrent)), ops)];
    }
}

// An LSTM's bias with unitForgetBias: the forget gate's part starts at 1 and the others from the
// bias initializer, as in Keras.
class UnitForgetBias extends Initializer {
    constructor(initializer) {
        super({ "seed": initializer.seed });
        this.initializer = initializer;
    }

    initialize([width], random) {
        const units = width / 4;
        const input = this.initializer.initialize([units], random);
        const others = this.initializer.initialize([2 * units], random);
        // The initializer's values by position: it may give any array-like.
        return Float64Array.from([...Array.from(input), ...new Array(units).fill(1), ...Array.from(others)]);
    }
}

/**
 * Long short-term memory (Hochreiter and Schmidhuber 1997): besides its output, it keeps a memory
 * cell, and learned gates decide what of the cell to forget, what to add to it and what of it to
 * output, so it remembers over many steps. Its states are the output and the cell, in that order.
 */
export class LSTM extends Recurrent {
    static typeName = "lstm";
    static className = "LSTM";
    static options = ["recurrentActivation", "unitForgetBias"];
    static gates = 4;
    static states = 2;

    /**
     * @param options the recurrent layer options, and
     * - recurrentActivation: of the gates. Default "sigmoid".
     * - unitForgetBias:      true: the forget gate's bias starts at 1, so the cell keeps what it
     *                        holds at first. Default true.
     */
    constructor(options = {}) {
        super(options);
        const { recurrentActivation = "sigmoid", unitForgetBias = true } = options;
        this.recurrentActivation = resolveActivation(recurrentActivation);
        this.unitForgetBias = requireBoolean(this, "unitForgetBias", unitForgetBias);
    }

    biasStart() {
        return this.unitForgetBias ? new UnitForgetBias(this.biasInitializer) : this.biasInitializer;
    }

    sequenceOp(ops, projected, allowed, weights) {
        const names = sequenceNames(this, projected, weights.recurrent);
        return names === null ? null : ops.lstm(projected, weights.recurrent, allowed, this.goBackwards, ...names);
    }

    step(ops, part, states, weights) {
        const { units, activation, recurrentActivation } = this;
        return lstmCell(ops, part, states, { units, activation, recurrentActivation, "product": (output) => ops.matmul(output, weights.recurrent) });
    }
}

/**
 * A gated recurrent unit (Cho et al. 2014): an LSTM with fewer gates and no separate cell, so
 * fewer weights. An update gate z mixes the state before with a candidate: z · state + (1 - z) ·
 * candidate. With `resetAfter` (Keras's default, and what PyTorch's GRU computes), the reset gate
 * applies to the state's product, and the state has a bias of its own: the bias is [2, 3 · units],
 * the input's and the state's.
 */
export class GRU extends Recurrent {
    static typeName = "gru";
    static className = "GRU";
    static options = ["recurrentActivation", "resetAfter"];
    static gates = 3;
    static states = 1;

    /**
     * @param options the recurrent layer options, and
     * - recurrentActivation: of the gates. Default "sigmoid".
     * - resetAfter:          true: the reset gate applies after the state's product. Default true.
     */
    constructor(options = {}) {
        super(options);
        const { recurrentActivation = "sigmoid", resetAfter = true } = options;
        this.recurrentActivation = resolveActivation(recurrentActivation);
        this.resetAfter = requireBoolean(this, "resetAfter", resetAfter);
    }

    buildCell(features) {
        const width = 3 * this.units;
        this.kernel = this.addVariable("kernel", [features, width], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer });
        this.recurrentKernel = this.addVariable("recurrentKernel", [this.units, width], { "initializer": this.recurrentInitializer, "regularizer": this.recurrentRegularizer });
        const biasShape = this.resetAfter ? [2, width] : [width];
        this.bias = this.useBias ? this.addVariable("bias", biasShape, { "initializer": this.biasInitializer, "regularizer": this.biasRegularizer }) : null;
    }

    weightsOf(ops) {
        const width = 3 * this.units;
        const recurrent = ops.read(this.recurrentKernel);
        const bias = this.bias ? ops.read(this.bias) : null;
        if (this.resetAfter) {
            const row = (index) => (bias === null ? null : ops.reshape(ops.slice(bias, 0, index, 1), [width]));
            return { "kernel": ops.read(this.kernel), recurrent, "inputBias": row(0), "recurrentBias": row(1) };
        }
        // The state's product for the update and reset gates, and for the candidate, which the
        // reset gate scales before.
        return {
            "kernel": ops.read(this.kernel),
            "gates": ops.slice(recurrent, 1, 0, 2 * this.units),
            "candidate": ops.slice(recurrent, 1, 2 * this.units, this.units),
            "inputBias": bias
        };
    }

    // One op with resetAfter and a bias (the recurrent bias is the op's input); else unrolled.
    sequenceOp(ops, projected, allowed, weights) {
        const names = this.resetAfter && weights.recurrentBias !== null ? sequenceNames(this, projected, weights.recurrent, weights.recurrentBias) : null;
        return names === null ? null : ops.gru(projected, weights.recurrent, weights.recurrentBias, allowed, this.goBackwards, ...names);
    }

    step(ops, part, [state], weights) {
        const { units, activation, recurrentActivation } = this;
        if (this.resetAfter) {
            // The state's part of every gate with its bias, or the bias alone while the state is zero.
            const inner = gruInner(ops, state, weights.recurrentBias, (before) => ops.matmul(before, weights.recurrent));
            return gruCell(ops, part, state, inner, { units, activation, recurrentActivation });
        }
        const both = state === null ? null : ops.matmul(state, weights.gates);
        const own = (index) => (both === null ? null : gate(ops, both, index, units));
        const update = recurrentActivation(plus(ops, gate(ops, part, 0, units), own(0)), ops);
        const reset = state === null ? null : recurrentActivation(plus(ops, gate(ops, part, 1, units), own(1)), ops);
        const candidate = activation(plus(ops, gate(ops, part, 2, units), reset === null ? null : ops.matmul(ops.mul(reset, state), weights.candidate)), ops);
        return [gruMix(ops, update, state, candidate)];
    }
}
