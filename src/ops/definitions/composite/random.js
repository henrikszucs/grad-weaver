// randomNormal: normally distributed numbers, made of randomUniform's by Box–Muller, so that every
// backend draws the same ones from a seed, as it does uniform ones (ops/definitions/random.js).

import { defineOp } from "../../registry.js";
import { RANDOM_ATTRS, randomDType, randomShape } from "../random.js";

/**
 * Numbers of mean 0 and standard deviation 1, as float32, of `shape` (which may hold the batch
 * dimension): sqrt(-2 log1p(-u)) · cos(2π v), from two draws of randomUniform of the same
 * shape, seed and step, u from the stream "<stream>/radius" and v from "<stream>/angle". u is
 * below 1, so the log is finite; log1p(-u) is log(1 - u), which a GPU's log1p keeps accurate
 * for u near 0, where its log of a number near 1 may even come out above 0.
 */
defineOp({
    "name": "randomNormal",
    "inputs": ["step"],
    "attrs": RANDOM_ATTRS,
    "args": ["shape", "seed", "stream"],
    "shape": randomShape("randomNormal"),
    "dtype": randomDType("randomNormal"),
    "decompose": (ops, [step], { shape, seed, stream }) => {
        const draw = (part) => ops.randomUniform(step, shape, seed, `${stream}/${part}`);
        const radius = ops.sqrt(ops.mul(ops.log1p(ops.neg(draw("radius"))), -2));
        return ops.mul(radius, ops.cos(ops.mul(draw("angle"), 2 * Math.PI)));
    },
    // Nothing flows back into a step counter.
    "grad": () => [null]
});
