// The weights of a head of attention, as the CPU kernels compute them (attention-heads.js, and
// "wasm"'s): which pairs of step and position the masks leave, and softmax over each step's
// scores, as the decompositions round them (as js.softmax.rows). Softmax has a function per
// dtype, which calls Math.fround itself: through a rounding function passed in, V8 inlined the
// call only where its heuristics allowed, and a training step of the shakespeare benchmark on
// "wasm" took 434 ms instead of 410 when they did not.

import { MASKED } from "../../../ops/definitions/composite/attention.js";

/**
 * Fills `allowed` ([steps][positions]) with 1 for the pairs that the mask (bools from
 * mask[maskAt], `si` and `sj` apart for a step and a position) and the causal mask both leave,
 * and 0 for the others.
 */
export function allowedPairs(mask, maskAt, si, sj, { steps, positions, causal }, allowed) {
    for (let i = 0; i < steps; i++) {
        const seen = causal ? Math.min(positions, i + 1) : positions;
        const row = i * positions;
        for (let j = 0; j < positions; j++) {
            allowed[row + j] = j < seen && mask[maskAt + i * si + j * sj] !== 0 ? 1 : 0;
        }
    }
}

/**
 * Softmax over each step's scores, [steps][positions]: the scores are `sums` rounded to the dtype
 * where `allowed`, and MASKED elsewhere; the weights go to `weights`. Each step's largest score is
 * Math.max over the row in order, as reduceMax (NaN wins, and +0 beats -0).
 */
export const SOFTMAX = {
    "float32": (sums, weights, allowed, steps, positions) => {
        for (let row = 0; row < steps * positions; row += positions) {
            let largest = -Infinity;
            for (let j = row; j < row + positions; j++) {
                const score = allowed[j] ? Math.fround(sums[j]) : MASKED;
                weights[j] = score;
                largest = Math.max(largest, score);
            }
            let sum = 0;
            for (let j = row; j < row + positions; j++) {
                const exp = Math.fround(Math.exp(Math.fround(weights[j] - largest)));
                weights[j] = exp;
                sum += exp;
            }
            const total = Math.fround(sum);
            for (let j = row; j < row + positions; j++) {
                weights[j] = Math.fround(weights[j] / total);
            }
        }
    },
    "float64": (sums, weights, allowed, steps, positions) => {
        for (let row = 0; row < steps * positions; row += positions) {
            let largest = -Infinity;
            for (let j = row; j < row + positions; j++) {
                const score = allowed[j] ? sums[j] : MASKED;
                weights[j] = score;
                largest = Math.max(largest, score);
            }
            let sum = 0;
            for (let j = row; j < row + positions; j++) {
                const exp = Math.exp(weights[j] - largest);
                weights[j] = exp;
                sum += exp;
            }
            for (let j = row; j < row + positions; j++) {
                weights[j] /= sum;
            }
        }
    }
};
