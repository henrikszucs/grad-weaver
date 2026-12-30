// Rows of what generation holds between steps, moved (step 3 of docs/plans/done/2026-12-30-beam-search.md):
// row i of each value from then on is row rows[i] of what it was, for decoder.reorder() and beam
// search's beams. Rows may repeat and drop, so the batch becomes rows.length. Tensors on a GPU are
// gathered there, a resource's together by one Computation that the model keeps; tensors on the
// host are copied, and so are arrays of the steps fed.

import { sizeOf } from "../../core/graph/shape.js";
import { Tensor, VALUES } from "../../core/tensor/index.js";
import { Computation } from "../../ops/eager/computation.js";

// The Computation that gathers the rows of a resource's values, along their first axis. The rows
// come as float32, which every GPU holds (WebGL 1 holds no int32), exact for any batch.
const gathering = () => new Computation({
    "call": (ops, rows, ...values) => {
        const at = ops.cast(rows, "int32");
        return values.map((value) => ops.gather(value, at));
    }
});

/**
 * `rows` of reorder() for a batch of `batch`, checked: a non-empty array or typed array of
 * integers from 0 to batch - 1. Returns them as an array, or null where they are the rows in
 * their order, which moves nothing. `method` names the function in errors.
 */
export function rowsOf(rows, batch, method) {
    const valid = (Array.isArray(rows) || ArrayBuffer.isView(rows)) && rows.length > 0 && Array.prototype.every.call(rows, (row) => Number.isInteger(row) && row >= 0 && row < batch);
    if (!valid) {
        throw new RangeError(`${method} takes the rows to keep: a non-empty array of integers from 0 to ${batch - 1}, for the ${batch} sequence(s) fed.`);
    }
    const order = Array.from(rows);
    return order.length === batch && order.every((row, index) => row === index) ? null : order;
}

// A tensor on the host [batch, ...] with its rows in the order `rows`.
function hostRows(tensor, rows) {
    const [, ...rest] = tensor.shape;
    const size = sizeOf(rest);
    const values = tensor[VALUES];
    const data = new values.constructor(rows.length * size);
    rows.forEach((row, index) => data.set(values.subarray(row * size, (row + 1) * size), index * size));
    return new Tensor(data, [rows.length, ...rest], { "dtype": tensor.dtype });
}

/**
 * `tensors` ([batch, ...] each, on the host or on GPU resources) with their rows in the order
 * `rows`: new tensors, in their order; the old ones are freed. `kept(key, make)` keeps the
 * Computation (RunnerGeneration's kept()).
 */
export async function reorderRows(tensors, rows, kept) {
    const results = tensors.map((tensor) => (tensor.resource === "host" ? hostRows(tensor, rows) : null));
    const byResource = new Map();
    tensors.forEach((tensor, index) => {
        if (results[index] === null) {
            byResource.set(tensor.resource, [...(byResource.get(tensor.resource) ?? []), { tensor, index }]);
        }
    });
    try {
        for (const [resource, group] of byResource) {
            const host = new Tensor(Float32Array.from(rows), [rows.length]);
            const order = await host.to(resource).finally(() => host.dispose());
            try {
                const gathered = [await kept("generation.rows", gathering).run([order, ...group.map(({ tensor }) => tensor)])].flat();
                group.forEach(({ index }, position) => {
                    results[index] = gathered[position];
                });
            } finally {
                order.dispose();
            }
        }
    } catch (error) {
        results.forEach((tensor) => tensor?.dispose());
        throw error;
    }
    tensors.forEach((tensor) => tensor.dispose());
    return results;
}

/** A Map of tensors by name (held inputs) with their rows in the order `rows`, as reorderRows() moves them. */
export async function reorderNamed(named, rows, kept) {
    const moved = await reorderRows([...named.values()], rows, kept);
    return new Map([...named.keys()].map((name, index) => [name, moved[index]]));
}

/** Arrays of a batch's values, `size` values a row (the steps fed), with their rows in the order `rows`. */
export const reorderArrays = (arrays, rows, size) => arrays.map((values) => rows.flatMap((row) => Array.prototype.slice.call(values, row * size, (row + 1) * size)));
