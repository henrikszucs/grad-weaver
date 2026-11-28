// The `activations` namespace: what a layer's `activation` option accepts, and how to register
// an activation under a name.

import { ops } from "./ops.js";

export namespace activations {
    export type ActivationFunction = (x: ops.SymbolicTensor, ops: ops.OpBuilder) => ops.SymbolicTensor;

    /**
     * A registered name, or a function. Built in: "linear" (the default of a layer), "relu",
     * "sigmoid", and "softmax" (along the last axis).
     */
    export type Activation = string | ActivationFunction;

    /** Registers an activation under a name. */
    export function define(name: string, activation: ActivationFunction): void;
}
