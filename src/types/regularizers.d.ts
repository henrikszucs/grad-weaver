// The `regularizers` namespace: terms of a layer's weights that training minimises besides the
// losses, written with the op builder.

import { ops } from "./ops.js";

export namespace regularizers {
    /**
     * The base class of the regularizers, for one of one's own. A layer takes one per weight, as
     * an option (`kernelRegularizer`), and a layer of one's own gives it to `addVariable`. The
     * model adds its term to what `fit` minimises: once per weight, also where the layer is
     * shared, and not for a weight that does not train. As with `addLoss`, the term is not part of
     * the losses that `fit` and `evaluate` report (Keras adds it to the loss it reports). A saved
     * model keeps its terms. A built-in regularizer refuses an option it does not have with a
     * TypeError.
     */
    export class Regularizer {
        constructor(options?: {});
        /**
         * Regularizers of one's own: return the term of `weight`, a scalar float. A narrow weight
         * comes with the rounded values that the layer uses, in the dtype it is kept in (float32).
         */
        protected call(weight: ops.SymbolicTensor, ops: ops.OpBuilder): ops.SymbolicTensor;
    }

    export interface L1Options {
        /** The factor, 0 or more. Default: 0.01. */
        l1?: number;
    }

    /** l1 · Σ|w|: pulls every value towards 0 by the same amount, so that many end near 0. */
    export class L1 extends Regularizer {
        constructor(options?: L1Options);
    }

    export interface L2Options {
        /** The factor, 0 or more. Default: 0.01. */
        l2?: number;
    }

    /**
     * l2 · Σw²: pulls a value towards 0 in proportion to its size, so that none grows large. Its
     * gradient, 2 · l2 · w, goes through the optimizer; an optimizer's `weightDecay` does not.
     */
    export class L2 extends Regularizer {
        constructor(options?: L2Options);
    }

    export interface L1L2Options {
        /** The factor of Σ|w|, 0 or more. Default: 0. */
        l1?: number;
        /** The factor of Σw², 0 or more. Default: 0. */
        l2?: number;
    }

    /** l1 · Σ|w| + l2 · Σw². */
    export class L1L2 extends Regularizer {
        constructor(options?: L1L2Options);
    }
}
