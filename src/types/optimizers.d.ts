// The `optimizers` namespace: the base class of optimizers, which custom optimizers extend, and
// Adam.

import { ops } from "./ops.js";

export namespace optimizers {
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
}
