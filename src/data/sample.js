// The samples a Dataset loads, { x: [Tensor], y: [Tensor], pins, cached }: checking what the
// loader returned, the bytes a sample occupies in the cache, and its lifetime.

import { getDType } from "../core/dtype/index.js";
import { sizeOf } from "../core/graph/shape.js";
import { Tensor } from "../core/tensor/index.js";

// A sample part (x or y) as an array of tensors.
export function tensorList(value, part, definition) {
    const list = Array.isArray(value) ? value : [value];
    if (list.length === 0 || !list.every((item) => item instanceof Tensor)) {
        throw new TypeError(`The loader must return { x, y } where each is a Tensor or an array of Tensors; "${part}" is not (definition: ${describe(definition)}).`);
    }
    return list;
}

// A definition as text for an error message: its JSON, cut at 200 characters, or String() of
// it where JSON has nothing to say (undefined, a function, a symbol) or cannot say it (a
// BigInt, an object that refers to itself).
export function describe(definition) {
    let text;
    try {
        text = JSON.stringify(definition);
    } catch {
        text = undefined;
    }
    if (text === undefined) {
        return String(definition);
    }
    return text.length > 200 ? `${text.slice(0, 200)}...` : text;
}

// Host bytes a sample occupies, for the cache budget.
export function sampleBytes(sample) {
    let bytes = 0;
    for (const tensor of [...sample.x, ...sample.y]) {
        bytes += Math.ceil((sizeOf(tensor.shape) * getDType(tensor.dtype).bits) / 8);
    }
    return bytes;
}

export function disposeSample(sample) {
    [...sample.x, ...sample.y].forEach((tensor) => tensor.dispose());
}

// A sample is used by the cache and by every batch that is being built from it. It is
// disposed when the last of them lets go: `pins` counts the batches, `cached` is the cache.
export function unpin(sample) {
    sample.pins--;
    if (sample.pins === 0 && !sample.cached) {
        disposeSample(sample);
    }
}
