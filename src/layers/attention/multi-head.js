// MultiHeadAttention: each position of a sequence looks at the positions of another sequence (or
// of its own), with several heads, as in the Transformer (Vaswani et al. 2017). Its parts are
// AttentionHeads' (heads.js).

import { requireCount } from "../options.js";
import { AttentionHeads } from "./heads.js";

/**
 * Multi-head attention, as Keras's MultiHeadAttention. Connected to a query sequence
 * [batch, steps, features], and optionally to a value sequence and a key sequence
 * [batch, positions, features] (default: the query, and the key defaults to the value). Each head
 * projects them to queries and keys of `keyDim` numbers and to values of `valueDim`, weighs the
 * values of all positions by softmax(query . key / sqrt(keyDim)), and the results of the heads,
 * joined, are projected to [batch, steps, outputDim]. With `causal`, step t sees positions 0 to t
 * only: a model that writes a sequence does not see what comes next. With `mask`, the last input
 * says which positions each step may see: [batch, positions] (a PaddingMask of the tokens) or
 * [batch, steps, positions], bools or numbers (0: may not). A step that may see no position at
 * all weighs every position alike (softmax of equal scores): its result is finite but means
 * nothing, and such steps are usually padding, whose results the loss ignores.
 */
export class MultiHeadAttention extends AttentionHeads {
    static typeName = "multiHeadAttention";
    static className = "MultiHeadAttention";
    static options = ["heads", "keyDim", "valueDim", "outputDim"];

    /**
     * @param options the layer options, and
     * - heads:             the number of heads
     * - keyDim:            the size of each head's queries and keys
     * - valueDim:          the size of each head's values. Default: keyDim.
     * - outputDim:         the size of the result's last axis. Default: the query's.
     * - causal:            true: each step sees itself and the steps before it only. Default false.
     * - mask:              true: the last input, after the sequences, is a mask of what each step
     *                      may see. Default false.
     * - dropout:           the share of attention weights set to zero while training. Default 0.
     * - seed:              of that dropout. Default 0.
     * - rotary:            true, or { base } (default 10000): rotary positions, which rotate
     *                      each head's queries and keys by their positions (rotary.js); keyDim
     *                      must be even. Default false.
     * - useBias:           default true
     * - kernelInitializer: default GlorotUniform
     * - biasInitializer:   default Zeros
     * - kernelRegularizer, biasRegularizer: a term of each projection's weight that training
     *                      minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { heads, keyDim, valueDim = keyDim, outputDim = null } = options;
        this.heads = requireCount(this, "heads", heads);
        this.keyValueHeads = this.heads;
        this.keyDim = requireCount(this, "keyDim", keyDim);
        this.valueDim = requireCount(this, "valueDim", valueDim);
        this.outputDim = outputDim === null ? null : requireCount(this, "outputDim", outputDim);
        this.sized(options);
    }
}
