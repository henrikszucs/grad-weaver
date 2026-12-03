// Stacking the samples of a batch into tensors with a leading batch dimension, for Dataset.

import { sameDType } from "../core/dtype/index.js";
import { formatShape, sameShape, sizeOf } from "../core/graph/shape.js";
import { Tensor, VALUES } from "../core/tensor/index.js";

// Stacks the k-th tensor of every sample into one tensor with a leading batch dimension.
function stack(samples, part, index) {
    const first = samples[0][part][index];
    const size = sizeOf(first.shape);
    const firstValues = first[VALUES];
    const values = new firstValues.constructor(size * samples.length);
    samples.forEach((sample, position) => {
        const tensor = sample[part][index];
        // Two names of one layout are one dtype; the batch takes the name of the first sample.
        if (!tensor || !sameShape(tensor.shape, first.shape) || (tensor.dtype !== first.dtype && !sameDType(tensor.dtype, first.dtype))) {
            throw new RangeError(`Samples of one dataset must have the same shapes and dtypes, but "${part}" has ${formatShape(first.shape)} ${first.dtype} and ${tensor ? `${formatShape(tensor.shape)} ${tensor.dtype}` : "nothing"}.`);
        }
        values.set(position === 0 ? firstValues : tensor[VALUES], position * size);
    });
    return new Tensor(values, [samples.length, ...first.shape], { "dtype": first.dtype });
}

// Stacks every tensor of the samples: { x: [Tensor], y: [Tensor] }. Nothing is left behind
// if a sample does not fit the others.
export function stackAll(samples) {
    const made = [];
    try {
        const result = {};
        for (const part of ["x", "y"]) {
            const count = samples[0][part].length;
            const odd = samples.find((sample) => sample[part].length !== count);
            if (odd) {
                throw new RangeError(`Samples of one dataset must have the same number of tensors, but "${part}" has ${count} in one sample and ${odd[part].length} in another.`);
            }
            result[part] = samples[0][part].map((_, index) => {
                const tensor = stack(samples, part, index);
                made.push(tensor);
                return tensor;
            });
        }
        return result;
    } catch (error) {
        made.forEach((tensor) => tensor.dispose());
        throw error;
    }
}
