// The `losses` namespace: the base class of losses, which custom losses extend, and the
// built-in ones.

import { ops } from "./ops.js";
import { DTypeLike } from "./shared.js";

export namespace losses {
    /** A built-in loss refuses an option it does not have with a TypeError; a class of one's own takes any. */
    export interface LossOptions {
        name?: string;
    }

    /** What targets a loss or metric compares an output with: the shape starts with ops.BATCH. */
    export interface TargetFormat {
        shape: ops.Dimension[];
        dtype: DTypeLike;
    }

    export class Loss {
        constructor(options?: LossOptions);
        readonly name: string;
        /**
         * Custom losses: return one value per sample. `yPred` is the model output, with the batch
         * dimension, and `yTrue` its targets, as `targetOf` describes them.
         */
        protected call(
            yTrue: ops.SymbolicTensor,
            yPred: ops.SymbolicTensor,
            ops: ops.OpBuilder
        ): ops.SymbolicTensor;
        /**
         * The targets this loss compares `output` with. By default the output's own shape and
         * dtype: one target value per output value. Override it for targets of another kind, as
         * SparseSoftmaxCrossEntropy takes class numbers. The model makes its targets in this
         * format, and the output's metrics must take the same.
         */
        protected targetOf(output: ops.SymbolicTensor): TargetFormat;
    }

    /**
     * The mean of the squared differences over all values of a sample. An output of integers or
     * bools (and its targets) is cast to "float32" first, where a difference cannot wrap.
     */
    export class MeanSquaredError extends Loss {}

    /**
     * Cross-entropy for picking one class out of several. The output gives a score per class
     * along its last axis, with no activation (softmax is part of the loss). The targets are the
     * true class one-hot, or probabilities that add up to 1. An output with more axes than
     * [batch, classes] gives the mean over its positions.
     */
    export class SoftmaxCrossEntropy extends Loss {}

    export interface SparseSoftmaxCrossEntropyOptions extends LossOptions {
        /**
         * A class number whose positions count as a loss of 0: padding, say. The mean of a
         * sample is over all its positions, those included. Default: none.
         */
        ignoreClass?: number;
    }

    /**
     * SoftmaxCrossEntropy with the true class given as its number: an output of scores
     * [batch, ..., classes] takes targets [batch, ...] of int32, which take far less memory than
     * one-hot ones when there are many classes (the words of a vocabulary). A class number
     * outside 0 to classes - 1 counts as a loss of 0. For one-hot targets of the same classes,
     * the loss is SoftmaxCrossEntropy's, bit for bit.
     */
    export class SparseSoftmaxCrossEntropy extends Loss {
        constructor(options?: SparseSoftmaxCrossEntropyOptions);
        readonly ignoreClass: number | null;
    }

    /**
     * Cross-entropy for yes-or-no answers. Each output value is a score, with no activation:
     * above 0 means yes (the sigmoid is part of the loss). The targets are 1 or 0, or
     * probabilities. Several values per sample give their mean. As every built-in loss, it
     * calculates in floats: an output of integers or bools is cast to "float32" first.
     */
    export class BinaryCrossEntropy extends Loss {}
}
