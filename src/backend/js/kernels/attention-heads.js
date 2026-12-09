// The loops of the "js" kernels of attention and attentionGrad (attention.js), and of
// attentionDropout and attentionDropoutGrad with a job's `dropout` (attention-dropout.js), over a
// range of units, each a head of a sample, so that threads can share them. They do their decompositions'
// arithmetic (see composite.js): each of a head's six products in blocks of 4 by 4 results
// (multiplyBlocks(), as js.matmul.rows), each result's terms in order, in doubles, rounded once;
// softmax as js.softmax.rows (attention-softmax.js). A pair that is hidden gets no score and no
// gradient of its score, whose values the decompositions replace, and a term that is +-0 is left
// out where that changes no sum (attention-bounds.js). They keep the scores and weights of one
// head only, in arrays of the dtype, whose stores round as the decompositions do: so in a model
// of one dtype, multiplyBlocks() sees one kind of array, from attention and the matrix products
// alike (V8 optimizes a function for the kinds of arrays it has seen; Float64Arrays here made a
// shakespeare training step 8% slower).

import { gradientSizes } from "../../../ops/definitions/composite/attention.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { finiteRows, termsOf } from "./attention-bounds.js";
import { Dropout } from "./attention-dropout.js";
import { allowedPairs, SOFTMAX } from "./attention-softmax.js";
import { multiplyBlocks } from "./blocks.js";

const ARRAYS = { "float32": Float32Array, "float64": Float64Array };

/**
 * The weights of one head of one sample at a time, [steps][positions], as the decompositions
 * round them: a score is MASKED where the mask (broadcast to the scores [batch, heads, steps,
 * positions]) or the causal mask hides its pair (`allowed` 0), and the weights are softmax's of
 * each step's scores.
 */
export class Heads {
    constructor(query, key, mask, causal, dtype) {
        [this.batch, this.steps, this.heads, this.keyDim] = query.shape;
        this.positions = key.shape[1];
        this.maskStrides = broadcastSteps(mask.shape, [this.batch, this.heads, this.steps, this.positions]);
        Object.assign(this, { query, key, mask, causal, "softmax": SOFTMAX[dtype] });
        this.Floats = ARRAYS[dtype];
        this.sums = new this.Floats(this.steps * this.positions);
        this.weights = new this.Floats(this.steps * this.positions);
        this.allowed = new Uint8Array(this.steps * this.positions);
    }

    // Where row `index` of head h of sample b starts in a sequence of `length` rows of `size`.
    rowAt(b, index, h, length, size) {
        return ((b * length + index) * this.heads + h) * size;
    }

    /**
     * sums[i][j], [steps][positions]: the dot products of the head's rows of `rows` (steps of
     * `size` numbers from `rowsStart`) with those of `sequence` (positions from `sequenceStart`),
     * for the positions that a block of 4 steps may see: up to its last step with the causal mask.
     */
    pairs(rows, rowsStart, sequence, sequenceStart, size, sums) {
        const { steps, positions, causal } = this;
        const stride = this.heads * size;
        for (let i = 0; i < steps; i += 4) {
            const last = Math.min(steps, i + 4);
            const seen = causal ? Math.min(positions, last) : positions;
            multiplyBlocks(rows, rowsStart, stride, 1, sequence, sequenceStart, 1, stride, sums, 0, steps, size, seen, null, i, last, positions);
        }
    }

    // Computes the weights of head h of sample b.
    compute(b, h) {
        const { steps, positions, keyDim, sums, weights, allowed } = this;
        this.pairs(this.query.data, this.rowAt(b, 0, h, steps, keyDim), this.key.data, this.rowAt(b, 0, h, positions, keyDim), keyDim, sums);
        const [sb, sh, si, sj] = this.maskStrides;
        allowedPairs(this.mask.data, b * sb + h * sh, si, sj, this, allowed);
        this.softmax(sums, weights, allowed, steps, positions);
    }
}

/**
 * The product of `factors` ([rows][terms], row r's term k at r * rowStride + k * termStride) and
 * `sequence` (term k's `size` numbers from sequenceStart + k * stride), into rows of `result`
 * `stride` apart from `start`, in blocks of 4 rows; where the sequence is finite (looked at once a
 * block could leave terms out), a block sums only the terms between its first and last factor
 * that is not zero.
 */
function productOf(factors, rowStride, termStride, rows, terms, sequence, sequenceStart, stride, size, result, start) {
    let finite = null;
    for (let i = 0; i < rows; i += 4) {
        const last = Math.min(rows, i + 4);
        let [from, to] = termsOf(factors, rowStride, termStride, i, last, terms);
        if (from > 0 || to < terms) {
            finite ??= finiteRows(sequence, sequenceStart, terms, stride, size);
            [from, to] = finite ? [from, to] : [0, terms];
        }
        multiplyBlocks(factors, from * termStride, rowStride, termStride, sequence, sequenceStart + from * stride, stride, 1,
            result, start, rows, to - from, size, null, i, last, stride);
    }
}

// The units of an attention job: a head of a sample each.
export const headsOf = ({ query }) => query.shape[0] * query.shape[2];

// The dropout of a job (null without one), and the array of the weights that multiply the values:
// `weights`, or with dropout those it keeps.
function dropoutOf(dropout, all, dtype) {
    if (dropout === null) {
        return [null, all.weights];
    }
    return [new Dropout(dropout, all.heads, all.steps, all.positions, dtype), new all.Floats(all.steps * all.positions)];
}

/**
 * attention, or with `dropout` ({ rate, seed, stream, counter }) attentionDropout, for the units
 * [start, end): { query, key, value, mask: { data, shape }, causal, output }.
 */
export function attend({ query, key, value, mask, causal, dtype, output, dropout = null }, round, start, end) {
    const all = new Heads(query, key, mask, causal, dtype);
    const { steps, heads, positions, weights } = all;
    const [drops, kept] = dropoutOf(dropout, all, dtype);
    const valueDim = value.shape[3];
    for (let unit = start; unit < end; unit++) {
        const [b, h] = [Math.floor(unit / heads), unit % heads];
        all.compute(b, h);
        drops?.keep(b, h, weights, kept);
        // The weights times the values, each step's sum over the positions in order.
        productOf(kept, positions, 1, steps, positions, value.data, all.rowAt(b, 0, h, positions, valueDim), heads * valueDim, valueDim,
            output, all.rowAt(b, 0, h, steps, valueDim));
    }
}

/**
 * attentionGrad, or with `dropout` attentionDropoutGrad, for the units [start, end): { query, key,
 * value, mask, result, gradient, causal, output }.
 */
export function attendGrad({ query, key, value, mask, result, gradient, causal, dtype, output, dropout = null }, round, start, end) {
    const all = new Heads(query, key, mask, causal, dtype);
    const { steps, heads, keyDim, positions, weights, allowed } = all;
    const [drops, kept] = dropoutOf(dropout, all, dtype);
    const valueDim = value.shape[3];
    const [querySize, keySize, valueSize] = gradientSizes(query.shape, key.shape, value.shape);
    const [q, k, v, o, g] = [query.data, key.data, value.data, result.data, gradient.data];
    const products = new all.Floats(steps * positions);
    const scoresGrad = new all.Floats(steps * positions);
    const [keyStride, valueStride] = [heads * keyDim, heads * valueDim];
    for (let unit = start; unit < end; unit++) {
        const [b, h] = [Math.floor(unit / heads), unit % heads];
        const sampleStart = b * (querySize + keySize + valueSize);
        all.compute(b, h);
        drops?.keep(b, h, weights, kept, allowed);
        // Where the rows of this head start: steps of the query and gradient, positions of the
        // key and value.
        const [queryStart, gradientStart] = [all.rowAt(b, 0, h, steps, keyDim), all.rowAt(b, 0, h, steps, valueDim)];
        const [keyStart, valueStart] = [all.rowAt(b, 0, h, positions, keyDim), all.rowAt(b, 0, h, positions, valueDim)];
        // The scores' gradient: w (g . v - g . o), each op rounding as it stores, 0 where hidden.
        all.pairs(g, gradientStart, v, valueStart, valueDim, products);
        for (let i = 0; i < steps; i++) {
            const gAt = gradientStart + i * valueStride;
            let dot = 0;
            for (let d = 0; d < valueDim; d++) {
                dot += round(g[gAt + d] * o[gAt + d]);
            }
            dot = round(dot);
            if (drops === null) {
                for (let j = 0, at = i * positions; j < positions; j++, at++) {
                    scoresGrad[at] = allowed[at] ? round(weights[at] * round(round(products[at]) - dot)) : 0;
                }
                continue;
            }
            // With dropout, g . v is that of the pairs kept, scaled, and 0 for those dropped.
            const { dropped, scale } = drops;
            for (let j = 0, at = i * positions; j < positions; j++, at++) {
                scoresGrad[at] = allowed[at] ? round(weights[at] * round((dropped[at] ? 0 : round(products[at] * scale)) - dot)) : 0;
            }
        }
        // The query's: each step's sum over the positions of the scores' gradient times the key.
        productOf(scoresGrad, positions, 1, steps, positions, k, keyStart, keyStride, keyDim, output, sampleStart + h * keyDim);
        // The key's and the value's: each position's sums over the steps, of the scores' gradient
        // times the query, and of the weight times the gradient (read transposed where they are).
        productOf(scoresGrad, 1, positions, positions, steps, q, queryStart, keyStride, keyDim, output, sampleStart + querySize + h * keyDim);
        productOf(kept, 1, positions, positions, steps, g, gradientStart, valueStride, valueDim, output, sampleStart + querySize + keySize + h * valueDim);
    }
}
