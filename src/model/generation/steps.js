// What a Stepper (stepper.js) feeds the steps of generation and reads of them: the steps fed, one
// array each; a prompt laid out over the context; the zeros that the states start from; and the
// outputs at one step, read to the host.

import { BATCH } from "../../core/graph/batch.js";
import { sizeOf } from "../../core/graph/shape.js";
import { Tensor } from "../../core/tensor/index.js";

/** The shape of a graph input with the batch dimension `batch`. */
export const shapeOf = (input, batch) => input.shape.map((dimension) => (dimension === BATCH ? batch : dimension));

/**
 * Of `values` ([batch, steps, ...step] in order, `stepSize` values a step of a sequence): the
 * steps, each the values of every sequence at it, [batch, ...step].
 */
export function stepsOf(values, steps, batch, stepSize) {
    return Array.from({ "length": steps }, (_, index) => {
        const step = new Array(batch * stepSize);
        for (let sequence = 0; sequence < batch; sequence++) {
            for (let at = 0; at < stepSize; at++) {
                step[sequence * stepSize + at] = values[(sequence * steps + index) * stepSize + at];
            }
        }
        return step;
    });
}

/**
 * The values of the input written for a prompt's pass: `steps` ([batch, ...step] each) at the
 * start of a context of `context` steps, and zeros after them, whose results the causal layers
 * never look at.
 */
export function promptValues(steps, batch, context, stepSize) {
    const values = new Array(batch * context * stepSize).fill(0);
    steps.forEach((step, index) => {
        for (let sequence = 0; sequence < batch; sequence++) {
            for (let at = 0; at < stepSize; at++) {
                values[(sequence * context + index) * stepSize + at] = step[sequence * stepSize + at];
            }
        }
    });
    return values;
}

/** The states of `decoding` before the first step, zeros, for `batch` sequences: tensors on the host. */
export function zeroStates(decoding, graph, batch) {
    return decoding.states.map(({ input }) => {
        const symbolic = graph.inputs.get(input);
        const shape = shapeOf(symbolic, batch);
        return new Tensor(new Array(sizeOf(shape)).fill(0), shape, { "dtype": symbolic.dtype });
    });
}

/**
 * Of tensors [batch, steps, ...rest]: the values at step `at`, read to the host, each
 * { data, shape: [batch, ...rest], dtype }. The tensors are freed.
 */
export async function readOutputs(tensors, at) {
    try {
        return await Promise.all(tensors.map(async (tensor) => {
            const [batch, steps, ...rest] = tensor.shape;
            const all = await tensor.data();
            const size = sizeOf(rest);
            const data = new all.constructor(batch * size);
            for (let sequence = 0; sequence < batch; sequence++) {
                data.set(all.subarray((sequence * steps + at) * size, (sequence * steps + at + 1) * size), sequence * size);
            }
            return { data, "shape": [batch, ...rest], "dtype": tensor.dtype };
        }));
    } finally {
        tensors.forEach((tensor) => tensor.dispose());
    }
}
