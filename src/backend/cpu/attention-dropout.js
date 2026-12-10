// The dropout of the CPU kernels of attentionDropout and attentionDropoutGrad (js/kernels/attention-heads.js,
// and "wasm"'s), as their decompositions draw it (ops/definitions/composite/attention-dropout.js):
// the weight of step i and position j of head h of sample b is dropped where number
// ((b * heads + h) * steps + i) * positions + j of a draw of randomUniform of the step, the seed
// and the stream, of the scores' shape [batch, heads, steps, positions], is below the rate (both
// float32, the draws' dtype), and kept otherwise, times 1 / (1 - rate) in the dtype. The numbers
// come four at a time, a block of philoxInto(), as randomUniform's reference kernel draws them.
//
// A row draws its numbers up to its last pair that needs one: a weight that is not 0, or for the
// gradient a pair that is allowed (whose score's gradient depends on the draw). A weight of 0 is
// +0 kept or dropped. With a causal mask, that halves the numbers drawn.

import { hashString, philoxInto } from "../../core/random.js";

export class Dropout {
    /**
     * - dropout: { rate, seed, stream, counter } (the step), as the kernels' jobs hold them
     * - heads, steps, positions: the sizes of the scores; dtype: float32 or float64
     */
    constructor({ rate, seed, stream, counter }, heads, steps, positions, dtype) {
        Object.assign(this, { heads, steps, positions, counter, seed, "stream": hashString(stream) });
        // A number u = k 2^-24 (k the top 24 bits of a word) is below the rate as float32 where k
        // is below this (exact: both are multiples of a power of 2 within a double's precision).
        this.limit = Math.fround(rate) * 2 ** 24;
        this.scale = dtype === "float32" ? Math.fround(1 / (1 - rate)) : 1 / (1 - rate);
        // dropped[i * positions + j]: 1 where the pair (i, j) of the head is dropped.
        this.dropped = new Uint8Array(steps * positions);
        this.words = new Uint32Array(4);
    }

    // Draws for the pairs [0, end) of step i of head h of sample b, into `dropped`: a block of
    // four numbers at a time, number n of block floor(n / 4) being its word 3 - n mod 4.
    drawRow(b, h, i, end) {
        const { positions, words, dropped, limit, counter, seed, stream } = this;
        const first = ((b * this.heads + h) * this.steps + i) * positions;
        // Where the row's pairs are in `dropped`, less the number of each.
        const offset = i * positions - first;
        for (let block = Math.floor(first / 4), last = first + end; block * 4 < last; block++) {
            philoxInto(block >>> 0, Math.floor(block / 2 ** 32) >>> 0, counter, 0, seed, stream, words);
            const from = Math.max(block * 4, first);
            const to = Math.min(block * 4 + 4, last);
            for (let n = from; n < to; n++) {
                dropped[offset + n] = (words[3 - (n - block * 4)] >>> 8) < limit ? 1 : 0;
            }
        }
    }

    /**
     * Draws for head h of sample b, and writes into `kept` (an array of the dtype, which rounds as
     * it stores) the weights that multiply the values: each weight that dropout keeps, scaled, and
     * 0 where it drops one. With `allowed` (for the gradient), draws for every allowed pair too.
     */
    keep(b, h, weights, kept, allowed = null) {
        const { steps, positions, dropped, scale } = this;
        for (let i = 0; i < steps; i++) {
            const row = i * positions;
            let end = positions;
            while (end > 0 && weights[row + end - 1] === 0 && (allowed === null || allowed[row + end - 1] === 0)) {
                end--;
            }
            this.drawRow(b, h, i, end);
            // The weights from `end` on are +0, as softmax gives a 0.
            for (let j = 0, at = row; j < positions; j++, at++) {
                kept[at] = j < end && dropped[at] === 0 ? weights[at] * scale : 0;
            }
        }
    }
}
