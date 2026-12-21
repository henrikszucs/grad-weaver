// Stacking the samples of a batch into tensors with a leading batch dimension, for Dataset: on
// the GPU resource that holds every sample's tensor, by copies there (tensors on a resource,
// core/tensor/device.js), else on the host, reading back the tensors that are on a resource.

import { sameDType } from "../core/dtype/index.js";
import { formatShape, sameShape, sizeOf } from "../core/graph/shape.js";
import { withBuffer } from "../core/tensor/device.js";
import { onResource, PLACE, Tensor, VALUES } from "../core/tensor/index.js";

// Throws unless the tensors (the k-th of each sample's part) have one shape and dtype.
function requireAlike(tensors, part) {
    const [first] = tensors;
    for (const tensor of tensors) {
        // Two names of one layout are one dtype; the batch takes the name of the first sample.
        if (!tensor || !sameShape(tensor.shape, first.shape) || (tensor.dtype !== first.dtype && !sameDType(tensor.dtype, first.dtype))) {
            throw new RangeError(`Samples of one dataset must have the same shapes and dtypes, but "${part}" has ${formatShape(first.shape)} ${first.dtype} and ${tensor ? `${formatShape(tensor.shape)} ${tensor.dtype}` : "nothing"}.`);
        }
    }
}

// The place ({ resource, device, buffer }) that every tensor's is on one device, where the
// samples follow each other in its memory without a gap; else null.
function sharedPlace(tensors) {
    const places = tensors.map((tensor) => tensor[PLACE]);
    const [first] = places;
    if (first === null || places.some((place) => place?.device !== first.device)) {
        return null;
    }
    const { device } = first;
    const { dtype } = tensors[0];
    const size = sizeOf(tensors[0].shape);
    // A device that pads each sample (WebGPU's float16 in 2 bytes, an odd number of them) has
    // gaps; its batch is stacked on the host.
    return device.byteLength(dtype, size) * tensors.length === device.byteLength(dtype, size * tensors.length) ? first : null;
}

// Stacks the k-th tensor of every sample into one tensor with a leading batch dimension.
async function stack(samples, part, index) {
    const tensors = samples.map((sample) => sample[part][index]);
    requireAlike(tensors, part);
    const [first] = tensors;
    const shape = [samples.length, ...first.shape];
    const size = sizeOf(first.shape);
    const place = sharedPlace(tensors);
    if (place !== null) {
        const { device } = place;
        const each = device.byteLength(first.dtype, size);
        const buffer = await withBuffer(device, first.dtype, size * tensors.length, (target) => {
            tensors.forEach((tensor, position) => device.copy(tensor[PLACE].buffer, target, each, 0, position * each));
        });
        return onResource({ "resource": place.resource, device, buffer }, shape, first.dtype);
    }
    const arrays = await Promise.all(tensors.map((tensor) => (tensor.resource === "host" ? tensor[VALUES] : tensor.data())));
    // A batch of one sample on the host is its values as they are, which nothing changes (a graph
    // network's one sample, Cora's 15.5 MB of features, took 2.5 ms a step to copy).
    if (tensors.length === 1 && first.resource === "host") {
        return new Tensor(arrays[0], shape, { "dtype": first.dtype });
    }
    const values = new arrays[0].constructor(size * tensors.length);
    arrays.forEach((array, position) => values.set(array, position * size));
    return new Tensor(values, shape, { "dtype": first.dtype });
}

// The samples' weights as one tensor on the host, in a list, 1 for a sample without one; an empty
// list where no sample has one.
const weightsOf = (samples) => (samples.some(({ weight }) => typeof weight === "number") ? [new Tensor(Float32Array.from(samples, ({ weight }) => weight ?? 1), [samples.length])] : []);

// Stacks every tensor of the samples, and their weights: { x: [Tensor], y: [Tensor], weights:
// [Tensor] or [] }. Nothing is left behind if a sample does not fit the others.
export async function stackAll(samples) {
    const made = [];
    try {
        const result = {};
        for (const part of ["x", "y"]) {
            const count = samples[0][part].length;
            const odd = samples.find((sample) => sample[part].length !== count);
            if (odd) {
                throw new RangeError(`Samples of one dataset must have the same number of tensors, but "${part}" has ${count} in one sample and ${odd[part].length} in another.`);
            }
            result[part] = [];
            for (let index = 0; index < count; index++) {
                const tensor = await stack(samples, part, index);
                made.push(tensor);
                result[part].push(tensor);
            }
        }
        return { ...result, "weights": weightsOf(samples) };
    } catch (error) {
        made.forEach((tensor) => tensor.dispose());
        throw error;
    }
}
