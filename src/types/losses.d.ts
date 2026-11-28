// The `losses` namespace: the base class of losses, which custom losses extend, and the
// built-in ones.

import { ops } from "./ops.js";

export namespace losses {
    export interface LossOptions {
        name?: string;
    }

    export class Loss {
        constructor(options?: LossOptions);
        readonly name: string;
        /** Custom losses: return one value per sample. */
        protected call(
            yTrue: ops.SymbolicTensor,
            yPred: ops.SymbolicTensor,
            ops: ops.OpBuilder
        ): ops.SymbolicTensor;
    }

    export class MeanSquaredError extends Loss {}

    /**
     * Cross-entropy for picking one class out of several. The output gives a score per class
     * along its last axis, with no activation (softmax is part of the loss). The targets are the
     * true class one-hot, or probabilities that add up to 1. An output with more axes than
     * [batch, classes] gives the mean over its positions.
     */
    export class SoftmaxCrossEntropy extends Loss {}

    /**
     * Cross-entropy for yes-or-no answers. Each output value is a score, with no activation:
     * above 0 means yes (the sigmoid is part of the loss). The targets are 1 or 0, or
     * probabilities. Several values per sample give their mean.
     */
    export class BinaryCrossEntropy extends Loss {}
}
