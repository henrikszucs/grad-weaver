// Random numbers in the graph, from the counter-based generator of core/random.js. A number is
// a pure function of its seed, stream, step and position, so every backend computes the same
// ones, and a model that is saved and resumed draws what it would have drawn.

import { batchCount } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { requireSeed } from "../../core/random.js";
import { defineOp } from "../registry.js";

// The attributes of an op that draws numbers (randomUniform, and randomNormal, which is made of
// it: composite/random.js), and its rules: the step is a uint32 scalar, the result float32.
export const RANDOM_ATTRS = {
    "shape": { "type": "shape" },
    "seed": { "type": "int", "default": 0 },
    "stream": { "type": "string", "default": "" }
};

// Checks that `op` takes its step as a scalar: the shape of its step input.
export function requireStep(op, shape) {
    if (shape.length !== 0) {
        throw new RangeError(`${op} takes the step as a scalar, but got shape ${formatShape(shape)}.`);
    }
}

// Checks that `op` takes its step as uint32: the dtype of its step input.
export function requireStepDType(op, dtype) {
    if (dtype !== "uint32") {
        throw new TypeError(`${op} takes the step as uint32, not ${dtype}.`);
    }
}

export function randomShape(op) {
    return ([step], { shape, seed }) => {
        requireStep(op, step);
        requireSeed(seed, `The seed of ${op}`);
        if (batchCount(shape) > 1) {
            throw new RangeError(`${op}: shape ${formatShape(shape)} has more than one batch dimension.`);
        }
        return shape;
    };
}

export function randomDType(op) {
    return ([step]) => {
        requireStepDType(op, step);
        return "float32";
    };
}

/**
 * Numbers uniform in [0, 1) as float32, of `shape` (which may hold the batch dimension). Each
 * is a multiple of 2^-24: the top 24 bits of a Philox4x32-10 word, which float32 holds exactly.
 * Element i is word 3 - (i mod 4) of block n = floor(i / 4), and block n is
 * philox([n mod 2^32, floor(n / 2^32), step, 0], [seed, hash(stream)]): the order in which a
 * Random(seed, stream) of core/random.js hands out its words, with the step in the third word
 * of the counter. `step` is a uint32 scalar. A model feeds the number of training steps, so
 * that each step draws new numbers (see context.randomUniform in model/build/forward.js).
 */
defineOp({
    "name": "randomUniform",
    "inputs": ["step"],
    "attrs": RANDOM_ATTRS,
    "args": ["shape", "seed", "stream"],
    "shape": randomShape("randomUniform"),
    "dtype": randomDType("randomUniform"),
    // Nothing flows back into a step counter.
    "grad": () => [null]
});
