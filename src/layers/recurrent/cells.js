// The recurrent layers SimpleRNN, LSTM and GRU: each is the cell that the base class
// (recurrent.js) runs at every step, an LSTM's and a GRU's those of the ops of a whole sequence
// (ops/definitions/composite/recurrent-cells.js), which they emit where they can. Their weights are
// Keras's: a kernel [features, gates * units] for the input, a recurrent kernel [units, gates *
// units] for the state, and a bias, with the gates in Keras's order (LSTM: input, forget,
// candidate, output; GRU: update, reset, candidate). A SimpleRNN's and an LSTM's bias can be two,
// the input's and the state's, as PyTorch's (recurrentBias): a GRU's are with resetAfter.

import { nameOf, resolve as resolveActivation } from "../../activations/index.js";
import { inDType } from "../../activations/shared.js";
import { promote } from "../../core/dtype/index.js";
import { Initializer } from "../../initializers/index.js";
import { gate, gruCell, gruInner, gruMix, lstmCell, plus, sequenceTakes } from "../../ops/definitions/composite/recurrent-cells.js";
import { requireBoolean } from "../options.js";
import { Recurrent } from "./recurrent.js";

// The option recurrentBias of a SimpleRNN or an LSTM (see Recurrent's buildCell()).
const recurrentBiasOf = (layer, { recurrentBias = false }) => requireBoolean(layer, "recurrentBias", recurrentBias);

// A bias of two rows [2, width] (a GRU's with resetAfter; a SimpleRNN's and an LSTM's with
// recurrentBias) as the rows, in the dtype of a sequence of `dtype` where that is wider: a
// precision plan keeps ops on weights alone in their dtype (float32 under compile.precision
// "float64"), which would round the rows' sums and their gradients.
function biasRows(ops, bias, dtype) {
    const both = inDType(ops, bias, promote(bias.dtype, dtype));
    return [0, 1].map((index) => ops.reshape(ops.slice(both, 0, index, 1), [both.shape[1]]));
}

// A SimpleRNN's or an LSTM's `weights` (Recurrent's weightsOf()): of two biases (recurrentBias)
// their sum, which the input's part of every gate takes, where it took the one bias.
function summedBias(layer, weights, ops, dtype) {
    if (layer.recurrentBias && weights.inputBias !== null) {
        weights.inputBias = ops.add(...biasRows(ops, weights.inputBias, dtype));
    }
    return weights;
}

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
    static options = ["recurrentBias"];
    static gates = 1;
    static states = 1;

    /**
     * @param options the recurrent layer options, and
     * - recurrentBias: true: two biases, the input's and the state's, [2, units], as nn.RNN's
     *                  bias_ih and bias_hh. Default false.
     */
    constructor(options = {}) {
        super(options);
        this.recurrentBias = recurrentBiasOf(this, options);
    }

    weightsOf(ops, dtype) {
        return summedBias(this, super.weightsOf(ops, dtype), ops, dtype);
    }

    step(ops, part, [state], weights) {
        return [this.activation(state === null ? part : ops.add(part, ops.matmul(state, weights.recurrent)), ops)];
    }
}

// An LSTM's bias with unitForgetBias: the forget gate's part starts at 1 and the others from the
// bias initializer, as in Keras. Of two biases (recurrentBias), the input's does, and the state's
// is the initializer's alone: their sum starts at 1 there.
class UnitForgetBias extends Initializer {
    constructor(initializer) {
        super({ "seed": initializer.seed });
        this.initializer = initializer;
    }

    initialize(shape, random) {
        const width = shape[shape.length - 1];
        const units = width / 4;
        const input = this.initializer.initialize([units], random);
        const others = this.initializer.initialize([2 * units], random);
        const state = shape.length === 2 ? this.initializer.initialize([width], random) : [];
        // The initializer's values by position: it may give any array-like.
        return Float64Array.from([...Array.from(input), ...new Array(units).fill(1), ...Array.from(others), ...Array.from(state)]);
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
    static options = ["recurrentActivation", "unitForgetBias", "recurrentBias"];
    static gates = 4;
    static states = 2;

    /**
     * @param options the recurrent layer options, and
     * - recurrentActivation: of the gates. Default "sigmoid".
     * - unitForgetBias:      true: the forget gate's bias starts at 1, so the cell keeps what it
     *                        holds at first. Default true.
     * - recurrentBias:       true: two biases, the input's and the state's, [2, 4 · units], as
     *                        nn.LSTM's bias_ih and bias_hh. Default false.
     */
    constructor(options = {}) {
        super(options);
        const { recurrentActivation = "sigmoid", unitForgetBias = true } = options;
        this.recurrentActivation = resolveActivation(recurrentActivation);
        this.unitForgetBias = requireBoolean(this, "unitForgetBias", unitForgetBias);
        this.recurrentBias = recurrentBiasOf(this, options);
    }

    biasStart() {
        return this.unitForgetBias ? new UnitForgetBias(this.biasInitializer) : this.biasInitializer;
    }

    weightsOf(ops, dtype) {
        return summedBias(this, super.weightsOf(ops, dtype), ops, dtype);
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

    weightsOf(ops, dtype) {
        const recurrent = ops.read(this.recurrentKernel);
        const bias = this.bias ? ops.read(this.bias) : null;
        if (this.resetAfter) {
            // Read in the order they always were, so that a GRU of float32 builds the graph it did.
            const kernel = ops.read(this.kernel);
            const [inputBias, recurrentBias] = bias === null ? [null, null] : biasRows(ops, bias, dtype);
            return { kernel, recurrent, inputBias, recurrentBias };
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
