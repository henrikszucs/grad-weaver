// What the attention layers share about their inputs: one to three sequences (query, value and
// key) and, with `mask: true`, a mask after them; checking their shapes and dtypes, in build()
// and again in call() for a node made by share(), whose sequences may differ in length; and the
// options every attention layer has: causal, mask, dropout and seed.

import { getDType } from "../../core/dtype/index.js";
import { isBatch } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { requireSeed } from "../../core/random.js";
import { differsFrom } from "../mask.js";

export function positiveInteger(layer, option, value) {
    if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a positive integer.`);
    }
    return value;
}

/** Reads the options of every attention layer onto it: causal, mask, dropout and seed. */
export function attentionOptions(layer, { causal = false, mask = false, dropout = 0, seed = 0 }) {
    if (typeof dropout !== "number" || !(dropout >= 0 && dropout < 1)) {
        throw new TypeError(`Layer "${layer.name}": "dropout" must be a number from 0 up to, but not including, 1.`);
    }
    layer.causal = Boolean(causal);
    layer.mask = Boolean(mask);
    layer.dropout = dropout;
    layer.seed = requireSeed(seed, `Layer "${layer.name}": "seed"`);
}

// Checks the shape of a mask, without the batch dimension: one value per position of the key, or
// one per step of the query and position.
function checkMask(layer, shape, steps, positions) {
    if (!(shape.length === 1 && shape[0] === positions) && !(shape.length === 2 && shape[0] === steps && shape[1] === positions)) {
        throw new RangeError(`Layer "${layer.name}": its mask must be [${positions}] (one value per position) or [${steps}, ${positions}] (per step and position) besides the batch dimension, but it is ${formatShape(shape)}.`);
    }
}

// The inputs of a layer (shapes or values): { sequences, mask }, the mask null without `mask`.
const split = (layer, inputs) => ({ "sequences": layer.mask ? inputs.slice(0, -1) : inputs, "mask": layer.mask ? inputs.at(-1) : null });

/**
 * Checks the shapes an attention layer is built for (without the batch dimension), and returns
 * those of its sequences, [length, features] each: { query, value, key }, the value the query's
 * where it has none, and the key the value's.
 */
export function sequenceShapes(layer, shapes) {
    const { sequences, mask } = split(layer, shapes);
    if (sequences.length < 1 || sequences.length > 3) {
        const connected = `${shapes.length} ${shapes.length === 1 ? "is" : "are"} connected`;
        throw new RangeError(layer.mask
            ? `Layer "${layer.name}" takes one to three inputs (query, value, key) and then its mask, but ${connected}.`
            : `Layer "${layer.name}" takes one to three inputs (query, value, key), but ${connected}.`);
    }
    for (const shape of sequences) {
        if (shape.length !== 2) {
            throw new RangeError(`Layer "${layer.name}" takes sequences [batch, steps, features], but got an input of ${formatShape(shape)} besides the batch dimension.`);
        }
    }
    const [query, value = query, key = value] = sequences;
    if (key[0] !== value[0]) {
        throw new RangeError(`Layer "${layer.name}": the key and the value need one number of positions, but have ${key[0]} and ${value[0]}.`);
    }
    if (mask) {
        checkMask(layer, mask, query[0], key[0]);
    }
    return { query, value, key };
}

/**
 * The inputs of an attention layer's call(), checked: { query, value, key, mask, steps,
 * positions }, the value the query where there is none, the key the value, and the mask as
 * bools (numbers other than 0 allow), [batch, positions] or [batch, steps, positions], or null.
 */
export function sequenceInputs(layer, inputs, ops) {
    const { sequences, mask } = split(layer, inputs);
    for (const input of sequences) {
        if (!isBatch(input.shape[0]) || getDType(input.dtype).kind !== "float") {
            throw new TypeError(`Layer "${layer.name}" takes float sequences with the batch dimension first, but got ${formatShape(input.shape)} of ${input.dtype}.`);
        }
    }
    const [query, value = query, key = value] = sequences;
    const steps = query.shape[1];
    const positions = key.shape[1];
    if (mask) {
        if (!isBatch(mask.shape[0])) {
            throw new TypeError(`Layer "${layer.name}" takes a mask with the batch dimension first, but got ${formatShape(mask.shape)} of ${mask.dtype}.`);
        }
        checkMask(layer, mask.shape.slice(1), steps, positions);
    }
    const allowed = mask === null || mask.dtype === "bool" ? mask : differsFrom(ops, mask, 0);
    return { query, value, key, "mask": allowed, steps, positions };
}
