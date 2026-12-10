// The `metrics` namespace: the base class of metrics, which custom metrics extend with
// accumulators of their own, and the built-in ones.

import { losses } from "./losses.js";
import { ops } from "./ops.js";
import { Shape } from "./shared.js";

export namespace metrics {
    /** A built-in metric refuses an option it does not have with a TypeError; a class of one's own takes any. */
    export interface MetricOptions {
        name?: string;
        /** Index of the model output this metric measures. Default: 0. */
        output?: number;
    }

    export class Metric {
        constructor(options?: MetricOptions);
        readonly name: string;
        /** Index of the model output this metric measures. */
        readonly output: number;
        /**
         * Custom metrics: declare accumulator variables here. `outputShape`: the shape of the
         * output the metric measures, without the batch dimension. The accumulators must be sums
         * over the samples: on several resources each counts its own share, and they are added up.
         */
        protected build(outputShape: Shape): void;
        /** Custom metrics: add one batch to the accumulators. */
        protected update(yTrue: ops.SymbolicTensor, yPred: ops.SymbolicTensor, ops: ops.OpBuilder): void;
        /** Custom metrics: compute the value from the accumulators. */
        protected result(ops: ops.OpBuilder): ops.SymbolicTensor;
        protected addVariable(name: string, shape: Shape, options?: ops.VariableOptions): ops.Variable;
        /**
         * The targets this metric takes for `output`, as Loss.targetOf describes them: by default
         * the output's own shape and dtype. They must be those of the output's loss.
         */
        protected targetOf(output: ops.SymbolicTensor): losses.TargetFormat;
    }

    /**
     * Peak signal-to-noise ratio in decibels, 10 * log10(maxValue^2 / mean squared error), over
     * every value of the epoch, calculated in "float64" for every dtype of the output (uint8
     * pixels too). `maxValue`: the largest value the signal can have, a positive number.
     * Default 1.
     */
    export class PSNR extends Metric {
        constructor(options?: MetricOptions & { maxValue?: number });
    }

    /**
     * The share of samples whose highest score is the true class's: the class with the largest
     * target. A tie for the highest score counts as right if the true class is among them. With
     * more axes than [batch, classes], every position counts. A position with a NaN among its
     * scores (or its targets) is never right.
     */
    export class CategoricalAccuracy extends Metric {}

    /**
     * CategoricalAccuracy with the true class given as its number, for
     * SparseSoftmaxCrossEntropy: targets [batch, ...] of int32. A class number outside 0 to
     * classes - 1 is never right, and neither is a position with a NaN among its scores.
     * `ignoreClass`: a class number whose positions are not counted at all (padding). Default:
     * none.
     */
    export class SparseCategoricalAccuracy extends Metric {
        constructor(options?: MetricOptions & { ignoreClass?: number });
        readonly ignoreClass: number | null;
    }

    /**
     * The share of positions whose true class, the one with the largest target, is among the `k`
     * highest scores. Scores that tie with the true class's do not count against it: with a `k` of
     * 1 it is CategoricalAccuracy. `k`: a whole number of 1 or more. Default 5.
     */
    export class TopKCategoricalAccuracy extends CategoricalAccuracy {
        constructor(options?: MetricOptions & { k?: number });
        readonly k: number;
    }

    /**
     * TopKCategoricalAccuracy with the true class given as its number, for
     * SparseSoftmaxCrossEntropy: with a `k` of 1 it is SparseCategoricalAccuracy, whose
     * `ignoreClass` it takes too.
     */
    export class SparseTopKCategoricalAccuracy extends SparseCategoricalAccuracy {
        constructor(options?: MetricOptions & { k?: number; ignoreClass?: number });
        readonly k: number;
    }

    /**
     * The share of yes-or-no answers that are right, over every value of the output: a score
     * above `threshold` means yes, and so does a target above 0.5. A score that is NaN is a
     * wrong answer.
     */
    export class BinaryAccuracy extends Metric {
        /**
         * threshold: default 0, which suits scores (it is a probability of 0.5); use 0.5 for an
         * output that gives probabilities.
         */
        constructor(options?: MetricOptions & { threshold?: number });
        readonly threshold: number;
    }

    /** The options of the metrics that count classes: Precision, Recall, F1 and MeanIoU. */
    export interface ClassCountsOptions extends MetricOptions {
        /**
         * What the output and its targets are. Default "binary".
         * - "binary": yes-or-no answers, every value of the output one; a target above 0.5 means
         *   yes (BinaryCrossEntropy).
         * - "categorical": a score per class on the last axis, and targets of the same shape, whose
         *   largest is the true class (SoftmaxCrossEntropy).
         * - "sparse": the same scores, and class numbers, int32 (SparseSoftmaxCrossEntropy).
         */
        kind?: "binary" | "categorical" | "sparse";
        /**
         * For "binary": a score above it means yes. Default 0, which suits scores; use 0.5 for an
         * output that gives probabilities.
         */
        threshold?: number;
        /** For "sparse": a class number whose positions are not counted (padding). Default: none. */
        ignoreClass?: number;
    }

    /** The options of Precision, Recall and F1. */
    export interface ClassScoreOptions extends ClassCountsOptions {
        /**
         * For "categorical" and "sparse": how the classes' values become one. Default "macro".
         * - "macro": their mean, each class alike, one that never appears (a value of 0) included.
         * - "weighted": their mean, weighted by how often each is the true class.
         * - "micro": the value of the counts of all classes added up.
         */
        average?: "macro" | "micro" | "weighted";
        /** For "categorical" and "sparse", instead of `average`: the class whose value to give. */
        classId?: number;
    }

    /**
     * The share of the answers "this class" that are right, over the whole epoch; for yes-or-no
     * answers, of the answers "yes". 0 where there is no such answer. A position with a NaN among
     * its scores predicts no class.
     */
    export class Precision extends Metric {
        constructor(options?: ClassScoreOptions);
        readonly kind: "binary" | "categorical" | "sparse";
        readonly threshold: number;
        readonly ignoreClass: number | null;
        readonly average: "macro" | "micro" | "weighted";
        readonly classId: number | null;
    }

    /**
     * The share of a class's positions that are found, over the whole epoch; for yes-or-no answers,
     * of the targets "yes". 0 where there are none. A position with a NaN among its scores is not
     * found.
     */
    export class Recall extends Metric {
        constructor(options?: ClassScoreOptions);
        readonly kind: "binary" | "categorical" | "sparse";
        readonly threshold: number;
        readonly ignoreClass: number | null;
        readonly average: "macro" | "micro" | "weighted";
        readonly classId: number | null;
    }

    /**
     * The harmonic mean of precision and recall, high only where both are. 0 for a class that is
     * neither predicted nor there.
     */
    export class F1 extends Metric {
        constructor(options?: ClassScoreOptions);
        readonly kind: "binary" | "categorical" | "sparse";
        readonly threshold: number;
        readonly ignoreClass: number | null;
        readonly average: "macro" | "micro" | "weighted";
        readonly classId: number | null;
    }

    /**
     * The mean over the classes of intersection over union, for segmentation: the positions where a
     * class is both predicted and true, over those where it is either, counted over the whole
     * epoch. A class that is neither predicted nor there is left out of the mean. Yes-or-no answers
     * are two classes, "no" (the background) and "yes".
     */
    export class MeanIoU extends Metric {
        constructor(options?: ClassCountsOptions);
        readonly kind: "binary" | "categorical" | "sparse";
        readonly threshold: number;
        readonly ignoreClass: number | null;
    }

    /**
     * The area under a curve of yes-or-no answers, over every value of the output: how well the
     * scores put "yes" (a target above 0.5) above "no", whatever threshold is chosen. It is an
     * approximation from counts at evenly spaced thresholds, as Keras's. 0 for "roc" where the
     * targets are all "yes" or all "no", and for "pr" where none is "yes". A score that is NaN is as
     * wrong as can be.
     */
    export class AUC extends Metric {
        constructor(options?: MetricOptions & {
            /**
             * "roc" (the default): the share of "yes" found over the share of "no" taken for "yes"; 1
             * is perfect, 0.5 guessing. "pr": precision over recall, which says more where "yes" is
             * rare.
             */
            curve?: "roc" | "pr";
            /** How many thresholds, from 0 to 1, the curve is calculated at: 2 or more. Default 200. */
            thresholds?: number;
            /**
             * true (the default): the output gives scores, which the sigmoid turns into
             * probabilities. false: it gives probabilities.
             */
            fromScores?: boolean;
        });
        readonly curve: "roc" | "pr";
        readonly thresholds: number;
        readonly fromScores: boolean;
    }

    /**
     * The mean of |prediction - target| over every value of the epoch. An output of integers or
     * bools is cast to "float32" first, where a difference cannot wrap.
     */
    export class MeanAbsoluteError extends Metric {}
}
