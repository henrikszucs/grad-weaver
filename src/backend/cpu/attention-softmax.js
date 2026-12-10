// The weights of a head of attention, as the CPU kernels compute them (js/kernels/attention-heads.js,
// and "wasm"'s): which pairs of step and position the masks leave, and softmax over each step's
// scores, as the decompositions round them (as js.softmax.rows); and the gradient of its scores.
// Softmax has a function per dtype, which calls Math.fround itself: through a rounding function
// passed in, V8 inlined the call only where its heuristics allowed, and a training step of the
// shakespeare benchmark on "wasm" took 434 ms instead of 410 when they did not.

import { MASKED } from "../../ops/definitions/composite/attention.js";
import { broadcastSteps } from "../../ops/reference/util.js";

// Where the rows of head h of sample b start in a sequence [batch, length, heads, width] (query,
// key, value, result, gradient): its row r is r * heads * width further on.
export const headStart = (b, h, heads, length, width) => ((b * length) * heads + h) * width;

// The strides of a mask of `shape` along the scores [batch, heads, steps, positions], to which it
// broadcasts: 0 along an axis it has not, or has once.
export const maskStrides = (shape) => broadcastSteps(shape, [0, 0, 0, 0]);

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

/**
 * The scores' gradient of a head, [steps][positions], in place of `products` (an array of the
 * dtype that holds g . v): w (g . v - g . o) where the pair is `allowed`, each op rounding as it
 * stores (`round`), and 0 where it is hidden. With `drops` (attention-dropout.js), g . v is that of
 * the pairs kept, scaled, and 0 for those dropped. Step i's row of the gradient starts at
 * g[gAt + i * stride], and of the result at o[oAt + i * stride], `size` numbers each.
 */
export function scoresGradient(g, gAt, o, oAt, stride, size, products, weights, allowed, drops, round, { steps, positions }) {
    for (let i = 0; i < steps; i++) {
        let dot = 0;
        for (let d = 0, gi = gAt + i * stride, oi = oAt + i * stride; d < size; d++) {
            dot += round(g[gi + d] * o[oi + d]);
        }
        dot = round(dot);
        const row = i * positions;
        if (drops === null) {
            for (let at = row; at < row + positions; at++) {
                products[at] = allowed[at] ? round(weights[at] * round(products[at] - dot)) : 0;
            }
            continue;
        }
        const { dropped, scale } = drops;
        for (let at = row; at < row + positions; at++) {
            products[at] = allowed[at] ? round(weights[at] * round((dropped[at] ? 0 : round(products[at] * scale)) - dot)) : 0;
        }
    }
}
