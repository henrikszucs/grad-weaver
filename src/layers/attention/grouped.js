// GroupQueryAttention: multi-head attention in which several query heads share one key and value
// head (Ainslie et al. 2023), as recent language models have it: fewer keys and values to compute
// and keep for a long sequence. Its parts are AttentionHeads' (heads.js), which repeats the key and
// value heads for the attention op.

import { requireCount } from "../options.js";
import { AttentionHeads } from "./heads.js";

/**
 * Grouped-query attention, as Keras's GroupQueryAttention. Connected as MultiHeadAttention is: a
 * query sequence [batch, steps, features], and optionally a value and a key sequence. The query
 * is projected to `queryHeads` heads of `headDim` numbers, the key and the value to
 * `keyValueHeads` heads each; query heads 0 to r - 1 (r = queryHeads / keyValueHeads) use key and
 * value head 0, the next r head 1, and so on. The heads' results, joined, are projected to the
 * query's features. With keyValueHeads equal to queryHeads it is MultiHeadAttention; with one, it
 * is multi-query attention.
 */
export class GroupQueryAttention extends AttentionHeads {
    static typeName = "groupQueryAttention";
    static className = "GroupQueryAttention";
    static options = ["headDim", "queryHeads", "keyValueHeads"];

    /**
     * @param options the layer options, and
     * - headDim:           the size of each head's queries, keys and values
     * - queryHeads:        the number of query heads
     * - keyValueHeads:     the number of key and value heads, which divides queryHeads
     * - causal, mask, dropout, seed, rotary, useBias, kernelInitializer, biasInitializer,
     *   kernelRegularizer, biasRegularizer: as
     *   MultiHeadAttention's
     */
    constructor(options = {}) {
        super(options);
        const { headDim, queryHeads, keyValueHeads } = options;
        this.heads = requireCount(this, "queryHeads", queryHeads);
        this.keyValueHeads = requireCount(this, "keyValueHeads", keyValueHeads);
        if (this.heads % this.keyValueHeads !== 0) {
            throw new RangeError(`Layer "${this.name}": "keyValueHeads" must divide "queryHeads", so that each key and value head serves as many query heads, but they are ${this.keyValueHeads} and ${this.heads}.`);
        }
        this.keyDim = requireCount(this, "headDim", headDim);
        this.valueDim = this.keyDim;
        this.outputDim = null;
        this.sized(options);
    }
}
