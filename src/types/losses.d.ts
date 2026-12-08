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

    /** The mean of the absolute differences over all values of a sample: less moved by a few large errors. */
    export class MeanAbsoluteError extends Loss {}

    export interface HuberOptions extends LossOptions {
        /** Where the loss turns from squared to absolute, a positive number. Default: 1. */
        delta?: number;
    }

    /**
     * Huber's loss, as Keras's: half the squared difference x where |x| <= delta, and
     * `delta * |x| - delta² / 2` beyond. Squared errors near the targets, absolute ones far
     * from them.
     */
    export class Huber extends Loss {
        constructor(options?: HuberOptions);
        readonly delta: number;
    }

    /**
     * The logarithm of the hyperbolic cosine of the difference: about x² / 2 near the targets and
     * |x| - log 2 far from them. Calculated so that it cannot overflow.
     */
    export class LogCosh extends Loss {}

    /**
     * The mean squared difference of log(1 + value), for outputs and targets that are not
     * negative: relative errors. Values below 1e-7 count as 1e-7, as in Keras.
     */
    export class MeanSquaredLogarithmicError extends Loss {}

    /** `100 * |y - ŷ| / |y|`, with |y| at least 1e-7, as in Keras. */
    export class MeanAbsolutePercentageError extends Loss {}

    export interface CosineSimilarityOptions extends LossOptions {
        /**
         * The axis of the vectors, counting the batch dimension as 0, or from the end if
         * negative; not the batch dimension. Default: -1, the last.
         */
        axis?: number;
    }

    /**
     * Minus the cosine of the angle between output and target along an axis, as Keras's: -1
     * where they point the same way, 1 where they are opposite. Each norm counts as at least
     * 1e-7, so a zero vector gives 0. Other axes give the mean over their positions.
     */
    export class CosineSimilarity extends Loss {
        constructor(options?: CosineSimilarityOptions);
        readonly axis: number;
    }

    /**
     * The negative log-likelihood of counts under Poisson distributions whose rates the output
     * gives as logarithms s: `exp(s) - y * s`. Log rates, as PyTorch's `PoissonNLLLoss` takes by
     * default; Keras's `Poisson` takes the rates themselves (its output `exp(s)` here).
     */
    export class Poisson extends Loss {}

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
