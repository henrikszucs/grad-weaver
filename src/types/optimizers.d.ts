// The `optimizers` namespace: the base class of optimizers, which custom optimizers extend,
// Adam, and AdamW.

import { ops } from "./ops.js";

export namespace optimizers {
    /**
     * A built-in optimizer refuses an option it does not have with a TypeError, and a number
     * that is not finite; a class of one's own takes any option.
     */
    export interface OptimizerOptions {
        /** A number, or a function of the step number. Default: 0.001. */
        learningRate?: number | ((step: number) => number);
        /** Scale gradients down when their global norm exceeds this. Default: off. */
        clipNorm?: number;
    }

    /** One trained variable and the gradient of the loss with respect to it. */
    export interface Update {
        variable: ops.Variable;
        /** Has the variable's shape and its `masterDType` (float32 for master weights). */
        gradient: ops.SymbolicTensor;
    }

    export class Optimizer {
        constructor(options?: OptimizerOptions);
        readonly learningRate: number | ((step: number) => number);
        readonly clipNorm?: number;
        /** The learning rate for a step (0 for the first one). */
        learningRateAt(step: number): number;
        /** Scales the gradients down together if their global norm exceeds `clipNorm`. */
        protected clip(ops: ops.OpBuilder, gradients: ops.SymbolicTensor[]): ops.SymbolicTensor[];
        /**
         * Custom optimizers: emit the ops of one update, with an `ops.assign` for every
         * variable in `updates` and for the optimizer's own state, which is declared with
         * `scope.addVariable`. `learningRate` is a "float64" scalar of the graph. Here
         * `ops.read(variable)` gives what is kept, the master of a variable with master
         * weights, and the assigned value must have that dtype (`variable.masterDType`).
         */
        protected apply(
            scope: ops.VariableScope,
            ops: ops.OpBuilder,
            updates: Update[],
            learningRate: ops.SymbolicTensor
        ): void;
    }

    export interface AdamOptions extends OptimizerOptions {
        /** Default: 0.9. */
        beta1?: number;
        /** Default: 0.999. */
        beta2?: number;
        /** Default: 1e-7. */
        epsilon?: number;
    }

    export class Adam extends Optimizer {
        constructor(options?: AdamOptions);
    }

    export interface AdamWOptions extends AdamOptions {
        /**
         * Decoupled weight decay: in every step, each trained variable first loses this share
         * of its value per unit of the learning rate (`w -= learningRate * weightDecay * w`,
         * with the learning rate of that step), and then gets Adam's update. A variable with
         * master weights decays its master. A non-negative number; 0 gives Adam's results.
         * Default: 0.004.
         */
        weightDecay?: number;
    }

    /**
     * AdamW (Loshchilov & Hutter 2019), as in Keras: Adam with decoupled weight decay. The
     * decay does not pass through Adam's averages, so it pulls every weight towards zero by the
     * same share of its value, however large its gradients are.
     */
    export class AdamW extends Adam {
        constructor(options?: AdamWOptions);
    }
}
