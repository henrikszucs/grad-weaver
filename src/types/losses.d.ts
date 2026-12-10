// The `losses` namespace: the base class of losses, which custom losses extend, and the
// built-in ones.

import { ops } from "./ops.js";
import { DTypeLike } from "./shared.js";

export namespace losses {
    /** A built-in loss refuses an option it does not have with a TypeError; a class of one's own takes any. */
    export interface LossOptions {
        name?: string;
        /**
         * What the mean over a batch, and over the samples of an epoch, divides by where classes or
         * samples have weights (`classWeights`, `positiveWeight`, `data.Sample.weight`). Without
         * weights the two are the same. Default: "weights".
         * - "weights": `Σ weight * loss / Σ weight`, as PyTorch's `CrossEntropyLoss` with `weight`:
         *   a sample of weight 2 counts as that sample twice. Where every weight is 0, the loss is 0.
         * - "samples": `Σ weight * loss / number of samples`, as Keras's `class_weight` and
         *   `sample_weight`, and PyTorch's `BCEWithLogitsLoss` with `pos_weight`.
         */
        divideBy?: "weights" | "samples";
    }

    /** What targets a loss or metric compares an output with: the shape starts with ops.BATCH. */
    export interface TargetFormat {
        shape: ops.Dimension[];
        dtype: DTypeLike;
    }

    export class Loss {
        constructor(options?: LossOptions);
        readonly name: string;
        readonly divideBy: "weights" | "samples";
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
         * Custom losses whose `call` multiplies by weights of its own (of classes, say): return
         * what each sample weighs, one value per sample, from the targets; with `divideBy`
         * "weights", the mean divides by them. Default: null, every sample weighs 1. Do not count
         * the weights of samples: the model multiplies by those.
         */
        protected weightOf(yTrue: ops.SymbolicTensor, ops: ops.OpBuilder): ops.SymbolicTensor | null;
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

    export interface LabelSmoothingOptions extends LossOptions {
        /**
         * From 0 to 1: the share of the true class's probability given to all classes alike, as
         * Keras's: targets y become `y * (1 - labelSmoothing) + labelSmoothing / classes` (2
         * classes for yes-or-no answers), which keeps a model from growing sure without bound.
         * Default: 0.
         */
        labelSmoothing?: number;
    }

    export interface ClassWeightsOptions extends LossOptions {
        /**
         * For classes that are not equally frequent or important: an array with a number of 0 or
         * more for each class, not all 0. The loss of a position is multiplied by the weight of its
         * true class (of targets that are probabilities, by the sum of each times its class's
         * weight), after label smoothing, as Keras does. What the mean divides by is `divideBy`'s.
         * Default: none, every position counts alike.
         */
        classWeights?: number[];
    }

    export interface PositiveWeightOptions extends LossOptions {
        /**
         * For "yes" answers that are rarer or more important than "no": what a yes counts, a
         * positive number, where a no counts 1. The loss of a value with the target y is multiplied
         * by `y * positiveWeight + (1 - y)`. What the mean divides by is `divideBy`'s: PyTorch's
         * `pos_weight` is this with "samples". Default: 1.
         */
        positiveWeight?: number;
    }

    export interface SoftmaxCrossEntropyOptions extends LabelSmoothingOptions, ClassWeightsOptions {}

    /**
     * Cross-entropy for picking one class out of several. The output gives a score per class
     * along its last axis, with no activation (softmax is part of the loss). The targets are the
     * true class one-hot, or probabilities that add up to 1. An output with more axes than
     * [batch, classes] gives the mean over its positions.
     */
    export class SoftmaxCrossEntropy extends Loss {
        constructor(options?: SoftmaxCrossEntropyOptions);
        readonly labelSmoothing: number;
        readonly classWeights: readonly number[] | null;
    }

    export interface SparseSoftmaxCrossEntropyOptions extends LabelSmoothingOptions, ClassWeightsOptions {
        /**
         * A class number whose positions count as a loss of 0: padding, say. The mean of a
         * sample is over all its positions, those included. With `classWeights`, these positions
         * weigh 0, as PyTorch's `ignore_index`: weights of 1 for every class give the mean over the
         * positions that count. Default: none.
         */
        ignoreClass?: number;
    }

    /**
     * SoftmaxCrossEntropy with the true class given as its number: an output of scores
     * [batch, ..., classes] takes targets [batch, ...] of int32, which take far less memory than
     * one-hot ones when there are many classes (the words of a vocabulary). A class number
     * outside 0 to classes - 1 names no class: a loss of 0, or with label smoothing only the
     * smoothing's share. Label smoothing makes no one-hot targets: the loss is `1 - α` times the
     * true class's term and α times the mean of every class's. Without it, the loss of one-hot
     * targets of the same classes is SoftmaxCrossEntropy's, bit for bit.
     */
    export class SparseSoftmaxCrossEntropy extends Loss {
        constructor(options?: SparseSoftmaxCrossEntropyOptions);
        readonly classWeights: readonly number[] | null;
        readonly ignoreClass: number | null;
        readonly labelSmoothing: number;
    }

    export interface BinaryCrossEntropyOptions extends LabelSmoothingOptions, PositiveWeightOptions {}

    /**
     * Cross-entropy for yes-or-no answers. Each output value is a score, with no activation:
     * above 0 means yes (the sigmoid is part of the loss). The targets are 1 or 0, or
     * probabilities. Several values per sample give their mean. As every built-in loss, it
     * calculates in floats: an output of integers or bools is cast to "float32" first.
     */
    export class BinaryCrossEntropy extends Loss {
        constructor(options?: BinaryCrossEntropyOptions);
        readonly positiveWeight: number;
        readonly labelSmoothing: number;
    }

    /**
     * The Kullback-Leibler divergence of the output's probabilities from the targets': `Σ y (log y
     * - log p)` over the classes, 0 where they agree. The output gives scores, as
     * SoftmaxCrossEntropy's (Keras's takes probabilities); the targets are probabilities, and a
     * term whose target is 0 is 0 (Keras counts it as 1e-7). It differs from SoftmaxCrossEntropy
     * by the targets' entropy alone: the same gradient. For distilling one model into another,
     * say.
     */
    export class KLDivergence extends Loss {}

    export interface FocalOptions extends LossOptions {
        /** How much the term of a sure right answer shrinks, `(1 - p)^gamma`: 0 or more. Default: 2. */
        gamma?: number;
        /** A weight from 0 to 1 (see each loss). Default: 0.25. */
        alpha?: number;
    }

    export interface BinaryFocalCrossEntropyOptions extends FocalOptions, LabelSmoothingOptions, PositiveWeightOptions {
        /** Weigh a yes by `alpha` and a no by `1 - alpha`. Default: false. */
        applyClassBalancing?: boolean;
    }

    /**
     * The focal cross-entropy of yes-or-no answers (Lin et al., 2017), as Keras's: the
     * BinaryCrossEntropy of scores, each value's times `(1 - pt)^gamma`, where pt is the
     * probability given the right answer, so that training dwells on the answers it gets wrong;
     * with class balancing, a yes counts `alpha` and a no `1 - alpha` besides. Takes scores, as
     * Keras's with `from_logits`.
     */
    export class BinaryFocalCrossEntropy extends Loss {
        constructor(options?: BinaryFocalCrossEntropyOptions);
        readonly gamma: number;
        readonly alpha: number;
        readonly applyClassBalancing: boolean;
        readonly positiveWeight: number;
        readonly labelSmoothing: number;
    }

    export interface SoftmaxFocalCrossEntropyOptions extends FocalOptions, LabelSmoothingOptions, ClassWeightsOptions {}

    /**
     * The focal cross-entropy for picking one class out of several, Keras's
     * CategoricalFocalCrossentropy of scores: `-alpha (1 - p)^gamma log p` of the true class's
     * probability p, or with targets of probabilities the sum of each class's such term times its
     * target. Scores and targets as SoftmaxCrossEntropy's.
     */
    export class SoftmaxFocalCrossEntropy extends Loss {
        constructor(options?: SoftmaxFocalCrossEntropyOptions);
        readonly classWeights: readonly number[] | null;
        readonly gamma: number;
        readonly alpha: number;
        readonly labelSmoothing: number;
    }

    export interface SparseSoftmaxFocalCrossEntropyOptions extends FocalOptions, ClassWeightsOptions {
        /** A class number whose positions count as a loss of 0, as SparseSoftmaxCrossEntropy's. Default: none. */
        ignoreClass?: number;
    }

    /**
     * SoftmaxFocalCrossEntropy with the true class given as its number, as
     * SparseSoftmaxCrossEntropy takes it: int32 targets [batch, ...]. A class number outside 0 to
     * classes - 1 counts as a loss of 0. The loss of one-hot targets of the same classes is
     * SoftmaxFocalCrossEntropy's, bit for bit.
     */
    export class SparseSoftmaxFocalCrossEntropy extends Loss {
        constructor(options?: SparseSoftmaxFocalCrossEntropyOptions);
        readonly classWeights: readonly number[] | null;
        readonly gamma: number;
        readonly alpha: number;
        readonly ignoreClass: number | null;
    }

    /**
     * The hinge loss of yes-or-no answers, as Keras's: `max(1 - y ŷ, 0)` for targets y of -1 and
     * 1, 0 where the output has the target's sign and is at least 1 in size. A target of 0 is
     * taken as -1, each on its own (Keras converts 0 and 1 only where every target of the batch
     * is one or the other). The output as it is, with no activation. Several values per sample
     * give their mean.
     */
    export class Hinge extends Loss {}

    /** Hinge's loss squared, `max(1 - y ŷ, 0)²`, smooth where the margin is reached. Targets as Hinge's. */
    export class SquaredHinge extends Loss {}

    /**
     * The hinge loss for picking one class out of several, as Keras's: `max(0, n - p + 1)` for
     * one-hot targets, where p is the true class's score and n the largest of the others' and 0.
     * 0 where the true class's score is at least 1 and leads every other by 1. Other axes than
     * [batch, classes] give the mean over their positions.
     */
    export class CategoricalHinge extends Loss {}

    /**
     * The Dice loss, `1 - 2 Σ y ŷ / (Σ y + Σ ŷ + 1e-7)` over a sample's positions (Keras's default
     * takes the whole batch at once): 0 where the output is the target, 1 where they do not
     * meet. For segmentation: outputs of probabilities, targets of 0 and 1.
     */
    export class Dice extends Loss {}

    export interface TverskyOptions extends LossOptions {
        /** The weight of false positives, `Σ (1 - y) ŷ`: 0 or more. Default: 0.5. */
        alpha?: number;
        /** The weight of false negatives, `Σ y (1 - ŷ)`: 0 or more. Default: 0.5. */
        beta?: number;
    }

    /**
     * The Tversky loss, `1 - TP / (TP + alpha FP + beta FN + 1e-7)` over a sample's positions, with
     * `TP = Σ y ŷ`: the Dice loss with false positives and false negatives weighed apart (with
     * 0.5 and 0.5 it is the Dice loss). A larger beta weighs a missed part of the target more:
     * for small objects, say.
     */
    export class Tversky extends Loss {
        constructor(options?: TverskyOptions);
        readonly alpha: number;
        readonly beta: number;
    }
}
