// What the attention kernels' products may leave out (js/kernels/attention-heads.js, and "wasm"'s): the terms
// whose factor is +0 or -0 where the other factor is finite. A sum that starts at +0 is never -0
// (in round-to-nearest, x + y is -0 only where both are -0), and adding +0 or -0 to a sum that is
// not -0 leaves it as it is, NaN and infinities included: so such a term can be left out of the
// sum, wherever it stands, and the sum is the same, bit for bit. The hidden pairs of a causal or
// padding mask make such terms: a weight of 0, or a score's gradient of 0.

/**
 * True if the `count` rows of `size` numbers from `start` of `data`, `stride` apart, are all
 * finite: then a term whose other factor is zero is zero too.
 */
export function finiteRows(data, start, count, stride, size) {
    for (let row = 0, at = start; row < count; row++, at += stride) {
        for (let d = 0; d < size; d++) {
            const x = data[at + d];
            // NaN for NaN and the infinities.
            if (x - x !== 0) {
                return false;
            }
        }
    }
    return true;
}

/**
 * [from, to): the terms of rows [rowStart, rowEnd) of `factors` (term k of row r at
 * r * rowStride + k * termStride, `terms` of them) outside which every factor of every row is
 * zero; [0, 0] where all of them are.
 */
export function termsOf(factors, rowStride, termStride, rowStart, rowEnd, terms) {
    let from = terms;
    let to = 0;
    for (let row = rowStart; row < rowEnd; row++) {
        const at = row * rowStride;
        let first = 0;
        while (first < from && factors[at + first * termStride] === 0) {
            first++;
        }
        from = first;
        let last = terms;
        while (last > to && factors[at + (last - 1) * termStride] === 0) {
            last--;
        }
        to = last;
    }
    return from < to ? [from, to] : [0, 0];
}
