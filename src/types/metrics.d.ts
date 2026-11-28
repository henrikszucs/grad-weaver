// The `metrics` namespace: the base class of metrics, which custom metrics extend with
// accumulators of their own, and the built-in ones.

import { ops } from "./ops.js";
import { Shape } from "./shared.js";

export namespace metrics {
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
    }

    export class PSNR extends Metric {
        constructor(options?: MetricOptions & { maxValue?: number });
    }

    /**
     * The share of samples whose highest score is the true class's: the class with the largest
     * target. A tie for the highest score counts as right if the true class is among them. With
     * more axes than [batch, classes], every position counts.
     */
    export class CategoricalAccuracy extends Metric {}

    /**
     * The share of yes-or-no answers that are right, over every value of the output: a score
     * above `threshold` means yes, and so does a target above 0.5.
     */
    export class BinaryAccuracy extends Metric {
        /**
         * threshold: default 0, which suits scores (it is a probability of 0.5); use 0.5 for an
         * output that gives probabilities.
         */
        constructor(options?: MetricOptions & { threshold?: number });
        readonly threshold: number;
    }

    /** The mean of |prediction - target| over every value of the epoch. */
    export class MeanAbsoluteError extends Metric {}
}
