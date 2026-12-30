// What a Stepper (stepper.js) feeds the steps of generation and reads of them: the steps fed, one
// array each; a prompt laid out over the context; the zeros that the states start from; and the
// outputs at one step, read to the host (on a GPU that step alone, selected there) or kept where
// they are, for beam search's step on the device (beams.js).

import { BATCH } from "../../core/graph/batch.js";
import { sizeOf } from "../../core/graph/shape.js";
import { Tensor, VALUES } from "../../core/tensor/index.js";
import { Computation } from "../../ops/eager/computation.js";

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

// The Computation that takes one step of tensors on a GPU there: indexSelect along the steps, the
// step a number cast to int32, so that its compiled steps serve every position.
const stepOf = () => new Computation({ "call": (ops, tensor, at) => ops.indexSelect(tensor, ops.reshape(ops.cast(at, "int32"), [1]), 1) });

/**
 * Of tensors [batch, steps, ...rest]: the values at step `at`, read to the host, each
 * { data, shape: [batch, ...rest], dtype }; or where `read` is false, tensors [batch, 1, ...rest]
 * where they were, which the caller frees. On a GPU the step is selected there first, by a
 * Computation that `runner` keeps, so that the other steps are not read (a prompt's pass); on the
 * host it is taken from the tensor's values, which are not copied whole. The tensors given are
 * freed, but those given back.
 */
export async function outputsAt(tensors, at, runner, read = true) {
    const kept = new Set();
    try {
        return await Promise.all(tensors.map(async (tensor) => {
            const [batch, steps, ...rest] = tensor.shape;
            const { dtype } = tensor;
            const shape = [batch, ...rest];
            if (!read && steps === 1) {
                kept.add(tensor);
                return tensor;
            }
            if (tensor.resource !== "host" && steps > 1) {
                const step = await runner.kept("generation.step", stepOf).run([tensor, at]);
                if (!read) {
                    return step;
                }
                try {
                    return { "data": await step.data(), shape, dtype };
                } finally {
                    step.dispose();
                }
            }
            const all = tensor.resource === "host" ? tensor[VALUES] : await tensor.data();
            const size = sizeOf(rest);
            const data = new all.constructor(batch * size);
            for (let sequence = 0; sequence < batch; sequence++) {
                data.set(all.subarray((sequence * steps + at) * size, (sequence * steps + at + 1) * size), sequence * size);
            }
            return read ? { data, shape, dtype } : new Tensor(data, [batch, 1, ...rest], { dtype });
        }));
    } finally {
        tensors.forEach((tensor) => kept.has(tensor) || tensor.dispose());
    }
}

/** Frees outputs that outputsAt() kept as tensors (those it read have nothing to free). */
export const dropOutputs = (outputs) => outputs?.forEach((output) => output.dispose?.());
