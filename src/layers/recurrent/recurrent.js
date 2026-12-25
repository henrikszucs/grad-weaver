// Recurrent: the base class of the recurrent layers (cells.js), which read a sequence step by step
// and keep a state, a memory of what they have read. An LSTM's or a GRU's whole sequence is one op
// where it can be (lstm, gru: ops/definitions/composite/recurrent.js), whose decomposition is the
// layer's cells; any other layer is unrolled when the graph is built: the number of steps is known
// then, so each step's cell becomes ops of the graph. See "Recurrent layers" in
// docs/plans/done/2026-12-07-ops-and-layers.md and docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md.

import { resolve as resolveActivation } from "../../activations/index.js";
import { getDType } from "../../core/dtype/index.js";
import { isBatch } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { stepThrough } from "../../ops/definitions/composite/recurrent-cells.js";
import { GlorotUniform, Orthogonal, Zeros } from "../../initializers/index.js";
import { Layer, requireInitializer, requireRegularizer } from "../layer.js";
import { differsFrom } from "../mask.js";
import { notStepwise, requireBoolean, requireCount } from "../options.js";

// Checks the shape of a mask, without the batch dimension: one value per step.
function checkMask(layer, shape, steps) {
    if (shape.length !== 1 || shape[0] !== steps) {
        throw new RangeError(`Layer "${layer.name}": its mask must be [${steps}] (one value per step) besides the batch dimension, but it is ${formatShape(shape)}.`);
    }
}

/**
 * A recurrent layer: [batch, steps, features] gives the output of the last step, [batch, units],
 * or with `returnSequences` that of every step, [batch, steps, units]. With `returnState` the
 * states after the last step follow as outputs of their own. With `mask`, the last input says
 * which steps hold real values ([batch, steps], bools or numbers, 0 for padding): a masked step
 * keeps the state as it was, and its output is the output before it, as in Keras.
 *
 * A subclass is a cell: `static gates` (the parts of its input's product, units each),
 * `static states` (how many it keeps; the first is its output), and step(), which makes the
 * next states.
 */
export class Recurrent extends Layer {
    static options = ["units", "activation", "useBias", "kernelInitializer", "recurrentInitializer", "biasInitializer", "returnSequences", "returnState",
        "goBackwards", "mask", "kernelRegularizer", "recurrentRegularizer", "biasRegularizer"];

    /**
     * @param options the layer options, and
     * - units:                the size of the state and of the output
     * - activation:           a registered name or a function (x, ops) => value. Default "tanh".
     * - useBias:              default true
     * - kernelInitializer:    of the input's weights. Default GlorotUniform.
     * - recurrentInitializer: of the state's weights. Default Orthogonal.
     * - biasInitializer:      default Zeros
     * - returnSequences:      true: the output of every step, not just the last. Default false.
     * - returnState:          true: the states after the last step are outputs too. Default false.
     * - goBackwards:          true: reads the sequence from its last step to its first. Default
     *                         false.
     * - mask:                 true: the last input says which steps hold real values. Default
     *                         false.
     * - kernelRegularizer, recurrentRegularizer, biasRegularizer: a term of the weight that
     *                         training minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { units, activation = "tanh", useBias = true, kernelInitializer = new GlorotUniform(), recurrentInitializer = new Orthogonal(),
            biasInitializer = new Zeros(), returnSequences = false, returnState = false, goBackwards = false, mask = false } = options;
        this.units = requireCount(this, "units", units);
        // Resolved here, so that an unknown name fails where the layer is created.
        this.activation = resolveActivation(activation);
        this.useBias = requireBoolean(this, "useBias", useBias);
        this.kernelInitializer = requireInitializer(this, "kernelInitializer", kernelInitializer, "GlorotUniform");
        this.recurrentInitializer = requireInitializer(this, "recurrentInitializer", recurrentInitializer, "Orthogonal");
        this.biasInitializer = requireInitializer(this, "biasInitializer", biasInitializer, "Zeros");
        this.returnSequences = requireBoolean(this, "returnSequences", returnSequences);
        this.returnState = requireBoolean(this, "returnState", returnState);
        this.goBackwards = requireBoolean(this, "goBackwards", goBackwards);
        this.mask = requireBoolean(this, "mask", mask);
        this.kernelRegularizer = requireRegularizer(this, "kernelRegularizer", options.kernelRegularizer);
        this.recurrentRegularizer = requireRegularizer(this, "recurrentRegularizer", options.recurrentRegularizer);
        this.biasRegularizer = requireRegularizer(this, "biasRegularizer", options.biasRegularizer);
        // What the layer was made with, but its name: Bidirectional makes its backward layer so.
        this.settings = { ...options };
        delete this.settings.name;
    }

    // A new layer like this one that reads its sequences the other way: Bidirectional's backward
    // layer.
    reversed() {
        return new this.constructor({ ...this.settings, "goBackwards": !this.goBackwards });
    }

    build(shapes) {
        const expected = this.mask ? 2 : 1;
        if (shapes.length !== expected) {
            const connected = `${shapes.length} ${shapes.length === 1 ? "is" : "are"} connected`;
            throw new RangeError(this.mask
                ? `Layer "${this.name}" takes a sequence and then its mask, but ${connected}.`
                : `Layer "${this.name}" takes one sequence, but ${connected}.`);
        }
        const [sequence] = shapes;
        if (sequence.length !== 2 || sequence[0] < 1) {
            throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, features] of one step or more, but got an input of ${formatShape(sequence)} besides the batch dimension.`);
        }
        if (this.mask) {
            checkMask(this, shapes[1], sequence[0]);
        }
        this.buildCell(sequence[1]);
    }

    // Declares the weights for inputs of `features` values a step: the input's kernel, the
    // state's (recurrent) kernel, and a bias, with one part per gate; with recurrentBias (a
    // SimpleRNN's and an LSTM's option) two, the input's and the state's, as rows [2, width].
    buildCell(features) {
        const width = this.constructor.gates * this.units;
        this.kernel = this.addVariable("kernel", [features, width], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer });
        this.recurrentKernel = this.addVariable("recurrentKernel", [this.units, width], { "initializer": this.recurrentInitializer, "regularizer": this.recurrentRegularizer });
        this.bias = this.useBias ? this.addVariable("bias", this.recurrentBias ? [2, width] : [width], { "initializer": this.biasStart(), "regularizer": this.biasRegularizer }) : null;
    }

    // The initializer of the bias.
    biasStart() {
        return this.biasInitializer;
    }

    // The weights, each read once for all the steps, for a sequence of `dtype`: { kernel,
    // recurrent, inputBias, ... }.
    weightsOf(ops, dtype) {
        return { "kernel": ops.read(this.kernel), "recurrent": ops.read(this.recurrentKernel), "inputBias": this.bias ? ops.read(this.bias) : null };
    }

    call(inputs, ops) {
        const { sequence, states } = this.unroll(inputs, ops);
        const result = this.returnSequences ? sequence(true, false) : states[0];
        return this.returnState ? [result, ...states] : result;
    }

    /**
     * One step (see Layer.decode()), from the states the step before left (context.state()),
     * zeros at first. Only a layer that reads forwards, without a mask, and gives every step's
     * output works one step at a time.
     */
    decode(inputs, ops, context) {
        if (this.goBackwards || this.mask || !this.returnSequences) {
            throw notStepwise(this, "works one step at a time only with returnSequences, without goBackwards and a mask");
        }
        const [x] = inputs;
        const batch = x.shape[0];
        const weights = this.weightsOf(ops, x.dtype);
        // The input's part of every gate, [batch, gates * units], as unroll() makes it for a step.
        let part = ops.reshape(ops.matmul(x, weights.kernel), [batch, weights.kernel.shape[1]]);
        if (weights.inputBias) {
            part = ops.add(part, weights.inputBias);
        }
        const before = Array.from({ "length": this.constructor.states }, (_, index) => context.state(`state${index}`, [this.units], part.dtype));
        const states = this.step(ops, part, before, weights);
        states.forEach((state, index) => context.setState(`state${index}`, state));
        const output = ops.reshape(states[0], [batch, 1, this.units]);
        return this.returnState ? [output, ...states] : output;
    }

    // [batch, steps, units] of the outputs [batch, units], in order.
    sequenceOf(ops, outputs) {
        const steps = outputs.map((output) => ops.reshape(output, [output.shape[0], 1, this.units]));
        return steps.length === 1 ? steps[0] : ops.concat(steps, 1);
    }

    /**
     * Emits every step: { states, sequence(read, zeroMasked) }, the states after the last step read
     * (the first step with goBackwards), and a function that gives every step's output, [batch,
     * steps, units], in the order read (`read`, from the last step with goBackwards: Keras's
     * sequences) or of the steps, with `zeroMasked` zeros at a masked step, not the output before
     * it (Bidirectional's sequences, as in Keras). One op where the cell can be one (sequenceOp()),
     * else step by step.
     */
    unroll(inputs, ops) {
        const [x, mask = null] = inputs;
        if (inputs.length !== (this.mask ? 2 : 1)) {
            throw new RangeError(`Layer "${this.name}" takes ${this.mask ? "a sequence and its mask" : "one sequence"}, but got ${inputs.length} inputs.`);
        }
        if (x.shape.length !== 3 || !isBatch(x.shape[0]) || getDType(x.dtype).kind !== "float") {
            throw new TypeError(`Layer "${this.name}" takes float sequences [batch, steps, features], but got ${formatShape(x.shape)} of ${x.dtype}.`);
        }
        const [batch, steps] = x.shape;
        let allowed = null;
        if (mask) {
            if (!isBatch(mask.shape[0])) {
                throw new TypeError(`Layer "${this.name}" takes a mask with the batch dimension first, but got ${formatShape(mask.shape)} of ${mask.dtype}.`);
            }
            checkMask(this, mask.shape.slice(1), steps);
            allowed = mask.dtype === "bool" ? mask : differsFrom(ops, mask, 0);
        }
        const weights = this.weightsOf(ops, x.dtype);
        // The input's part of every gate, for all steps at once: [batch, steps, gates * units].
        let projected = ops.matmul(x, weights.kernel);
        if (weights.inputBias) {
            projected = ops.add(projected, weights.inputBias);
        }
        const last = this.goBackwards ? 0 : steps - 1;
        const result = this.sequenceOp(ops, projected, allowed, weights);
        if (result !== null) {
            return this.cut(ops, result, allowed, last);
        }
        // The states start at zero, which null stands for: a cell skips what zeros would add. A
        // masked step keeps the states as they were.
        const after = stepThrough(ops, projected, allowed, {
            "reverse": this.goBackwards, "count": this.constructor.states, "units": this.units, "cell": (part, states) => this.step(ops, part, states, weights)
        });
        // Zeros at the masked steps by one select of the whole sequence, as cut() has them.
        const sequence = (read, zeroMasked) => {
            const reversed = read && this.goBackwards;
            const outputs = this.sequenceOf(ops, Array.from({ "length": steps }, (_, index) => after[reversed ? steps - 1 - index : index][0]));
            if (!zeroMasked || allowed === null) {
                return outputs;
            }
            const kept = ops.reshape(allowed, [batch, steps, 1]);
            return ops.select(reversed ? ops.flip(kept, [1]) : kept, outputs, ops.constant(0, [], outputs.dtype));
        };
        return { "states": after[last], sequence };
    }

    // { states, sequence } (see unroll()) of an op's result [batch, steps, states * units], the
    // states after each step, the last read at step `last`.
    cut(ops, result, allowed, last) {
        const [batch, steps] = result.shape;
        const { units } = this;
        const count = this.constructor.states;
        const after = ops.slice(result, 1, last, 1);
        const states = Array.from({ "length": count }, (_, index) => ops.reshape(count === 1 ? after : ops.slice(after, 2, index * units, units), [batch, units]));
        const sequence = (read, zeroMasked) => {
            let outputs = count === 1 ? result : ops.slice(result, 2, 0, units);
            if (zeroMasked && allowed !== null) {
                outputs = ops.select(ops.reshape(allowed, [batch, steps, 1]), outputs, ops.constant(0, [], outputs.dtype));
            }
            return read && this.goBackwards ? ops.flip(outputs, [1]) : outputs;
        };
        return { states, sequence };
    }

    // The whole sequence as one op, from the input's part of every gate (`projected`), the mask
    // of bools (or null) and the weights (weightsOf()): its result, or null where the cell cannot
    // be one, which unroll() then emits step by step.
    sequenceOp(ops, projected, allowed, weights) {
        return null;
    }

    // The cell: the states after one step, from the input's part `part` [batch, gates * units]
    // and the states before (null for zeros).
    step(ops, part, states, weights) {
        throw new Error(`Layer "${this.name}" does not implement step().`);
    }
}
