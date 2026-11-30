// The loops of the "js" kernels of attention and attentionGrad (attention.js), over a range of
// units, each a head of a sample, so that threads can share them. They do their decompositions'
// arithmetic (see composite.js): every product summed as js.matmul.rows sums it, a row of results
// at a time, each result's terms in order, in doubles, rounded once; softmax as js.softmax.rows. A
// pair that is hidden gets no score and no gradient of its score, whose values the decompositions
// replace. They keep the scores and weights of one head only.

import { MASKED } from "../../../ops/definitions/composite/attention.js";
import { gradientSizes } from "../../../ops/definitions/composite/attention-grad.js";
import { stridesOf } from "../../../ops/reference/util.js";

/**
 * The scores and weights of one head of one sample at a time, [steps][positions], as the
 * decompositions round them: a score is MASKED where the mask (broadcast to the scores [batch,
 * heads, steps, positions]) or the causal mask hides its pair (`allowed` 0), and the weights are
 * softmax's of each step's scores.
 */
export class Heads {
    constructor(query, key, mask, causal, round, value = null) {
        [this.batch, this.steps, this.heads, this.keyDim] = query.shape;
        this.positions = key.shape[1];
        const strides = stridesOf(mask.shape);
        const lead = 4 - mask.shape.length;
        this.maskStrides = [this.batch, this.heads, this.steps, this.positions].map((_, axis) => (axis < lead || mask.shape[axis - lead] === 1 ? 0 : strides[axis - lead]));
        Object.assign(this, { query, key, mask, causal, round });
        this.scores = new Float64Array(this.steps * this.positions);
        this.weights = new Float64Array(this.steps * this.positions);
        this.allowed = new Uint8Array(this.steps * this.positions);
        this.columns = new Float64Array(Math.max(this.keyDim, value === null ? 0 : value.shape[3]) * this.positions);
        this.columnsOf = null;
    }

    /**
     * Fills `sums` with the dot products of row `at` of `rows` (`size` numbers) with the rows of
     * head h of sample b of `sequence` (positions of `size` numbers), for positions 0 to `end`:
     * a row of positions at a time, as js.matmul.rows sums a product, each position's terms in order.
     */
    dots(rows, at, sequence, b, h, size, end, sums) {
        const { positions, heads, columns } = this;
        // The sequence's rows of this head as columns, [size][positions], once per head.
        const head = b * heads + h;
        if (this.columnsOf !== sequence || this.columnsAt !== head) {
            const start = this.rowAt(b, 0, h, positions, size);
            for (let j = 0; j < positions; j++) {
                for (let d = 0; d < size; d++) {
                    columns[d * positions + j] = sequence[start + j * heads * size + d];
                }
            }
            [this.columnsOf, this.columnsAt] = [sequence, head];
        }
        sums.fill(0, 0, end);
        for (let d = 0; d < size; d++) {
            const factor = rows[at + d];
            const column = d * positions;
            for (let j = 0; j < end; j++) {
                sums[j] += factor * columns[column + j];
            }
        }
    }

    // The positions that step i can see at most: up to itself with the causal mask.
    seen(i) {
        return this.causal ? Math.min(this.positions, i + 1) : this.positions;
    }

    // Where row `index` of head h of sample b starts in a sequence of `length` rows of `size`.
    rowAt(b, index, h, length, size) {
        return ((b * length + index) * this.heads + h) * size;
    }

    // Computes the scores and weights of head h of sample b.
    compute(b, h) {
        const { steps, positions, keyDim, round, scores, weights, allowed } = this;
        const mask = this.mask.data;
        const [sb, sh, si, sj] = this.maskStrides;
        const sums = new Float64Array(positions);
        for (let i = 0; i < steps; i++) {
            const end = this.seen(i);
            this.dots(this.query.data, this.rowAt(b, i, h, steps, keyDim), this.key.data, b, h, keyDim, end, sums);
            const maskAt = b * sb + h * sh + i * si;
            const row = i * positions;
            // Math.max over the row in order, as reduceMax: NaN wins, and +0 beats -0.
            let largest = -Infinity;
            for (let j = 0; j < positions; j++) {
                const kept = j < end && mask[maskAt + j * sj] !== 0;
                const score = kept ? round(sums[j]) : MASKED;
                allowed[row + j] = kept ? 1 : 0;
                scores[row + j] = score;
                largest = Math.max(largest, score);
            }
            let sum = 0;
            for (let j = 0; j < positions; j++) {
                const exp = round(Math.exp(round(scores[row + j] - largest)));
                weights[row + j] = exp;
                sum += exp;
            }
            const total = round(sum);
            for (let j = 0; j < positions; j++) {
                weights[row + j] = round(weights[row + j] / total);
            }
        }
    }
}

// The units of an attention job: a head of a sample each.
export const headsOf = ({ query }) => query.shape[0] * query.shape[2];

/** attention for the units [start, end): { query, key, value, mask: { data, shape }, causal, output }. */
export function attend({ query, key, value, mask, causal, output }, round, start, end) {
    const all = new Heads(query, key, mask, causal, round);
    const { steps, heads, positions, weights } = all;
    const valueDim = value.shape[3];
    const [v, out] = [value.data, output];
    const sums = new Float64Array(valueDim);
    const stride = heads * valueDim;
    for (let unit = start; unit < end; unit++) {
        const [b, h] = [Math.floor(unit / heads), unit % heads];
        all.compute(b, h);
        const valueStart = all.rowAt(b, 0, h, positions, valueDim);
        // The weights times the values, each step's sum over the positions in order.
        for (let i = 0; i < steps; i++) {
            sums.fill(0);
            for (let j = 0; j < positions; j++) {
                const weight = weights[i * positions + j];
                const vAt = valueStart + j * stride;
                for (let d = 0; d < valueDim; d++) {
                    sums[d] += weight * v[vAt + d];
                }
            }
            out.set(sums, all.rowAt(b, i, h, steps, valueDim));
        }
    }
}

/** attentionGrad for the units [start, end): { query, key, value, mask, result, gradient, causal, output }. */
export function attendGrad({ query, key, value, mask, result, gradient, causal, output }, round, start, end) {
    const all = new Heads(query, key, mask, causal, round, value);
    const { steps, heads, keyDim, positions, weights, allowed } = all;
    const valueDim = value.shape[3];
    const [querySize, keySize, valueSize] = gradientSizes(query.shape, key.shape, value.shape);
    const products = new Float64Array(positions);
    const [q, k, v, o, g, out] = [query.data, key.data, value.data, result.data, gradient.data, output];
    const scoresGrad = new Float64Array(steps * positions);
    const keySums = new Float64Array(keyDim);
    const valueSums = new Float64Array(valueDim);
    const [keyStride, valueStride] = [heads * keyDim, heads * valueDim];
    for (let unit = start; unit < end; unit++) {
        const [b, h] = [Math.floor(unit / heads), unit % heads];
        const sampleStart = b * (querySize + keySize + valueSize);
        all.compute(b, h);
        // Where the rows of this head start: steps of the query and gradient, positions of
        // the key and value.
        const [queryStart, gradientStart] = [all.rowAt(b, 0, h, steps, keyDim), all.rowAt(b, 0, h, steps, valueDim)];
        const [keyStart, valueStart] = [all.rowAt(b, 0, h, positions, keyDim), all.rowAt(b, 0, h, positions, valueDim)];
        // The scores' gradient: w (g . v - g . o), each op rounding as it stores, 0 where hidden.
        for (let i = 0; i < steps; i++) {
            const gAt = gradientStart + i * valueStride;
            let dot = 0;
            for (let d = 0; d < valueDim; d++) {
                dot += round(g[gAt + d] * o[gAt + d]);
            }
            dot = round(dot);
            all.dots(g, gAt, v, b, h, valueDim, all.seen(i), products);
            for (let j = 0; j < positions; j++) {
                const at = i * positions + j;
                scoresGrad[at] = allowed[at] ? round(weights[at] * round(round(products[j]) - dot)) : 0;
            }
        }
        // The query's: each step's sum over the positions of the scores' gradient times the key.
        for (let i = 0; i < steps; i++) {
            keySums.fill(0);
            for (let j = 0; j < positions; j++) {
                const factor = scoresGrad[i * positions + j];
                const kAt = keyStart + j * keyStride;
                for (let d = 0; d < keyDim; d++) {
                    keySums[d] += factor * k[kAt + d];
                }
            }
            out.set(keySums, sampleStart + (i * heads + h) * keyDim);
        }
        // The key's and the value's: each position's sums over the steps, of the scores'
        // gradient times the query, and of the weight times the gradient.
        for (let j = 0; j < positions; j++) {
            keySums.fill(0);
            valueSums.fill(0);
            for (let i = 0; i < steps; i++) {
                const factor = scoresGrad[i * positions + j];
                const weight = weights[i * positions + j];
                const qAt = queryStart + i * keyStride;
                const gAt = gradientStart + i * valueStride;
                for (let d = 0; d < keyDim; d++) {
                    keySums[d] += factor * q[qAt + d];
                }
                for (let d = 0; d < valueDim; d++) {
                    valueSums[d] += weight * g[gAt + d];
                }
            }
            out.set(keySums, sampleStart + querySize + (j * heads + h) * keyDim);
            out.set(valueSums, sampleStart + querySize + keySize + (j * heads + h) * valueDim);
        }
    }
}
