// The `activations` namespace: what a layer's `activation` option accepts, and how to register
// an activation under a name.

import { ops } from "./ops.js";

export namespace activations {
    export type ActivationFunction = (x: ops.SymbolicTensor, ops: ops.OpBuilder) => ops.SymbolicTensor;

    /**
     * A registered name, or a function. Built in:
     * - "linear": x, the default of a layer
     * - "relu": max(x, 0)
     * - "sigmoid": 1 / (1 + exp(-x))
     * - "softmax": probabilities along the last axis
     * - "tanh": the hyperbolic tangent
     * - "gelu": GELU as GPT-2 and BERT's original code calculate it, the tanh approximation
     *   0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), not the exact x Phi(x)
     * - "silu": x sigmoid(x), also called swish
     * - "leakyRelu": x where it is above 0, 0.2 x elsewhere (the default slope of Keras's
     *   leaky_relu)
     *
     * A float keeps its dtype through each of them; integers and bools give "float32", except
     * through "linear" and "relu".
     */
    export type Activation = string | ActivationFunction;

    /** Registers an activation under a name. */
    export function define(name: string, activation: ActivationFunction): void;
}
