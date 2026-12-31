// The values given for a model's inputs in a Computation (predict.js), checked as predict() checks
// them, and the batch they hold: what a model's pass is copied onto, its nodes added again by
// copyNodes() (core/graph/copy.js), their shapes made concrete at that batch.

import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape } from "../../core/graph/shape.js";
import { describeArgument } from "./signature.js";

/**
 * The values `given` for the inputs of a model's pass (as predict() takes them: one value, or an
 * array of a value or null per model input), one per model input, null where none is given;
 * checked, for `what` ("ops.predict()"): values of the call, of the input's shape after a batch
 * dimension and of its dtype, and none missing that the pass needs.
 */
export function inputsOf(graph, pass, given, what) {
    const { inputs } = pass;
    const label = (position) => `"${inputs[position].name}"`;
    let values;
    if (Array.isArray(given)) {
        if (given.length !== inputs.length) {
            throw new RangeError(`${what}: the model has ${inputs.length} input(s), but got an array of ${given.length}. An input that its outputs do not depend on may be null.`);
        }
        values = [...given];
    } else {
        const wanted = inputs.length === 1 ? [0] : inputs.flatMap((input, position) => (input.needed ? [position] : []));
        if (wanted.length !== 1) {
            throw new RangeError(`${what}: the model's outputs depend on the inputs ${wanted.map(label).join(", ")}: give them as an array, a value or null per model input.`);
        }
        values = inputs.map((_, position) => (position === wanted[0] ? given : null));
    }
    values.forEach((value, position) => {
        const { input, needed } = inputs[position];
        if (value === null || value === undefined) {
            if (needed) {
                throw new TypeError(`${what}: model input ${label(position)} (position ${position}) is ${String(value)}, but the outputs depend on it.`);
            }
            values[position] = null;
            return;
        }
        if (!(value instanceof SymbolicTensor) || value.graph !== graph) {
            throw new TypeError(`${what}: model input ${label(position)} is ${value instanceof SymbolicTensor ? "a value of another graph" : describeArgument(value)}, but it must be a value of this call.`);
        }
        const expected = input.shape.slice(1);
        if (value.shape.length !== input.shape.length || value.shape.slice(1).some((dimension, axis) => dimension !== expected[axis])) {
            throw new RangeError(`${what}: model input ${label(position)} takes values of shape [batch${expected.map((dimension) => `, ${dimension}`).join("")}], but got ${formatShape(value.shape)}.`);
        }
        if (value.dtype !== input.dtype) {
            throw new TypeError(`${what}: model input ${label(position)} takes "${input.dtype}", but got "${value.dtype}": ops.cast() converts a value.`);
        }
    });
    return values;
}

/** The batch size of the values given (inputsOf()): their first dimension, the same for each. */
export function batchOf(values, what) {
    const sizes = values.flatMap((value) => (value === null ? [] : [value.shape[0]]));
    if (sizes.length === 0) {
        throw new TypeError(`${what} needs a value for at least one model input, whose first dimension is the batch.`);
    }
    const differs = sizes.find((size) => size !== sizes[0]);
    if (differs !== undefined) {
        throw new RangeError(`${what}: the values given have batches of ${sizes[0]} and ${differs}: each model input takes the same batch.`);
    }
    if (sizes[0] < 1) {
        throw new RangeError(`${what}: the batch, the values' first dimension, must hold at least one sample.`);
    }
    return sizes[0];
}
