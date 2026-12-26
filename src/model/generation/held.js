// The inputs of a model that writes one of several inputs (`generation: { input }`,
// model/build/held.js) that are given once per sequence: the option `inputs` of generate() and of
// decoder().feed(), one entry per model input in the model's order, null in the place of the
// input written. Each held one is a tensor [batch, ...], or arrays: the values of one sequence (with
// one prompt), or one array of them per prompt. Here they become tensors on the host.

import { BATCH } from "../../core/graph/batch.js";
import { formatShape, sameShape, sizeOf } from "../../core/graph/shape.js";
import { Tensor } from "../../core/tensor/index.js";
import { modelInputOf } from "../build/index.js";

const INPUT = "input:";
const label = (name) => `"${name.slice(INPUT.length)}"`;

// Numbers in an array or a typed array.
const isNumbers = (value) => (Array.isArray(value) && value.every((each) => typeof each === "number")) || (ArrayBuffer.isView(value) && !(value instanceof DataView));

/**
 * The held inputs `given` of `built` for `batch` sequences, as tensors on the host by graph input
 * name ("input:<layer>"), the caller's to free; null for a model that holds none. `method` names the
 * function in errors. Throws where one is missing, of another shape or dtype, or where something is
 * given in the place of an input that is not held.
 */
export async function heldInputs(built, given, batch, method) {
    const { inputNames, graph, decoding } = built;
    const held = decoding.held?.inputs ?? [];
    const written = modelInputOf(decoding);
    if (held.length === 0) {
        if (given !== undefined) {
            throw new TypeError(`${method}: "inputs" are the held inputs of a model that writes one of several, but this one writes its one input, ${label(written)}.`);
        }
        return null;
    }
    if (!Array.isArray(given) || given.length !== inputNames.length) {
        throw new TypeError(`${method}: this model writes ${label(written)} given ${held.map(label).join(", ")}: "inputs" needs one entry per model input (${inputNames.length}), null in the place of ${label(written)}.`);
    }
    const tensors = new Map();
    try {
        for (const [position, name] of inputNames.entries()) {
            const value = given[position];
            if (!held.includes(name)) {
                if (value !== null && value !== undefined) {
                    throw new TypeError(`${method}: "inputs" has a value in the place of ${label(name)} (position ${position}), which ${name === written ? "is written" : "the outputs do not depend on"}: give null there.`);
                }
                continue;
            }
            tensors.set(name, await heldTensor(graph.inputs.get(name), value, batch, `${method}: the held input ${label(name)} (position ${position})`));
        }
    } catch (error) {
        tensors.forEach((tensor) => tensor.dispose());
        throw error;
    }
    return tensors;
}

// One held input as a tensor on the host of the graph input `symbolic`'s shape for `batch`
// sequences and of its dtype: a copy of a tensor, or the values of arrays.
async function heldTensor(symbolic, value, batch, what) {
    const shape = symbolic.shape.map((dimension) => (dimension === BATCH ? batch : dimension));
    const { dtype } = symbolic;
    if (value instanceof Tensor) {
        if (!sameShape(value.shape, shape)) {
            throw new RangeError(`${what} must be ${formatShape(shape)} for ${batch} sequence(s), but it is ${formatShape(value.shape)}.`);
        }
        if (value.dtype !== dtype) {
            throw new TypeError(`${what} must be of ${dtype}, but it is of ${value.dtype}.`);
        }
        return new Tensor(await value.data(), shape, { dtype });
    }
    const size = sizeOf(shape.slice(1));
    const rows = batch === 1 && isNumbers(value) ? [value] : value;
    if (!Array.isArray(rows) || rows.length !== batch || !rows.every((row) => isNumbers(row) && row.length === size)) {
        throw new TypeError(`${what} must be a tensor ${formatShape(shape)}, or ${batch === 1 ? `an array of ${size} number(s)` : `${batch} arrays of ${size} number(s), one per prompt`}.`);
    }
    return new Tensor(rows.flatMap((row) => Array.from(row)), shape, { dtype });
}
