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
        /** Custom metrics: declare accumulator variables here. */
        protected build(): void;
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

    /**
     * The mean of |prediction - target| over every value of the epoch. An output of integers or
     * bools is cast to "float32" first, where a difference cannot wrap.
     */
    export class MeanAbsoluteError extends Metric {}
}
