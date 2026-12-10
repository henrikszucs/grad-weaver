// The loops of the "wasm" kernels of attention and attentionGrad (attention.js), and with a job's
// `dropout` of attentionDropout and attentionDropoutGrad, whose dropout is the "js" kernels'
// (backend/js/kernels/attention-dropout.js), done in JavaScript as softmax is; over a range of
// units, each a head of a sample, as the "js" kernels' (backend/js/kernels/attention-heads.js),
// whose arithmetic they do step for step: a head's products (its scores, the weights times the
// values, and the gradient's products) in WebAssembly, with the products' functions (products.js
// multiply()), each element's terms in the order the "js" loops add them, in doubles from +0,
// rounded once; softmax and the scores' gradient in JavaScript, as the "js" kernels compute them,
// with Math.exp, as the reference does. So the results are the "js" kernels', bit for bit. As
// those, the scores and g . v stop at the positions that a few steps may see together (ROWS
// here, 4 there), and the other products leave out terms that are +-0 where that changes no sum
// (js/kernels/attention-bounds.js).
//
// Each thread has scratch memory of its own in the device's memory, for what the products read
// and write: the head's key (and value) as columns, [size][positions], its scores and weights,
// and the gradient's products and scores' gradient, [steps][positions], in the dtype. The
// JavaScript loops work on arrays of their own, of the dtype as the "js" kernels' (so that the
// softmax they share sees one kind of array per dtype), which a native copy fills from the
// memory and gives back to it.

import { finiteRows, termsOf } from "../../js/kernels/attention-bounds.js";
import { Dropout } from "../../js/kernels/attention-dropout.js";
import { allowedPairs, SOFTMAX } from "../../js/kernels/attention-softmax.js";
import { roundingOf } from "../../js/kernels/dtypes.js";
import { bufferOf, exportsOf } from "../threads.js";
import { multiply } from "./products.js";

const ARRAYS = { "float32": Float32Array, "float64": Float64Array };
// The rows of a head that one call computes where the causal mask or zeros bound its products:
// 8, two of the functions' blocks of 4; with 4, the calls cost 5% on 8 threads at shakespeare's
// shapes, and 16 was no faster (tests/bench/cpu-attention.mjs).
const ROWS = 8;

// The parts of a thread's scratch memory: [name, elements].
export function scratchParts({ steps, positions, keyDim, valueDim }, gradient) {
    const square = steps * positions;
    const parts = [["keys", keyDim * positions], ["scores", square], ["weights", square]];
    return gradient ? [...parts, ["values", valueDim * positions], ["products", square], ["scoresGrad", square]] : parts;
}

/**
 * The dot products of a head's steps (`operands.a`) with its positions (`operands.b`, as columns)
 * into `operands.c`, [steps][positions], `size` terms each, for the positions that ROWS steps
 * may see together: up to the last of them with the causal mask.
 */
function pairs(exports, operands, { steps, positions, causal }, size) {
    if (!causal) {
        multiply(exports, operands, steps, size, positions);
        return;
    }
    for (let i = 0; i < steps; i += ROWS) {
        const last = Math.min(steps, i + ROWS);
        multiply(exports, operands, steps, size, Math.min(positions, last), i, last);
    }
}

/**
 * The product of a head's factors (`operands.a`, [rows][terms], whose values `factors` holds in
 * JavaScript: term k of row r at r * rowStride + k * termStride) and rows of a sequence in
 * `memory` (`operands.b`, one a term, `columns` numbers each), ROWS rows at a time; where the
 * sequence is finite (looked at once some rows could leave terms out), they sum only the terms
 * between their first and last factor that is not zero. Rows one after the other with the same
 * terms are one call.
 */
function productOf(exports, memory, operands, factors, rowStride, termStride, rows, terms, columns) {
    const size = memory.BYTES_PER_ELEMENT;
    let [first, from, to] = [0, 0, terms];
    let isFinite = null;
    for (let i = 0; i < rows; i += ROWS) {
        let [start, end] = termsOf(factors, rowStride, termStride, i, Math.min(rows, i + ROWS), terms);
        if (start > 0 || end < terms) {
            isFinite ??= finiteRows(memory, operands.b / size, terms, operands.bks / size, columns);
            [start, end] = isFinite ? [start, end] : [0, terms];
        }
        if (i > first && (start !== from || end !== to)) {
            multiply(exports, { ...operands, "a": operands.a + from * operands.aks, "b": operands.b + from * operands.bks }, rows, to - from, columns, first, i);
            first = i;
        }
        [from, to] = [start, end];
    }
    multiply(exports, { ...operands, "a": operands.a + from * operands.aks, "b": operands.b + from * operands.bks }, rows, to - from, columns, first, rows);
}

/**
 * The heads [start, end) of a job (attention.js) on thread `thread`: attention's (`gradient`
 * false) or attentionGrad's.
 */
export function heads(job, start, end, thread, gradient) {
    const { steps, positions, heads: count, keyDim, valueDim } = job;
    const exports = exportsOf(job.key);
    const buffer = bufferOf(job.key, job.memoryBytes);
    const memory = new ARRAYS[job.dtype](buffer);
    const mask = new Uint8Array(buffer);
    const size = memory.BYTES_PER_ELEMENT;
    const round = roundingOf(job.dtype);
    // Byte addresses of this thread's scratch parts, and their element indices in `memory`.
    const base = job.scratch + thread * job.scratchBytes;
    const at = Object.fromEntries(Object.entries(job.offsets).map(([name, offset]) => [name, base + offset]));
    const index = (address) => address / size;
    // Where row `row` of head h of sample b starts in a sequence of `length` rows of `width`.
    const rowAt = (b, row, h, length, width) => ((b * length + row) * count + h) * width;
    // The rows of a head of a sequence at `sequence` as columns [width][positions], at `target`.
    const columns = (sequence, b, h, width, target) => {
        const from = index(sequence) + rowAt(b, 0, h, positions, width);
        const to = index(target);
        for (let j = 0; j < positions; j++) {
            for (let d = 0; d < width; d++) {
                memory[to + d * positions + j] = memory[from + j * count * width + d];
            }
        }
    };
    const square = steps * positions;
    const scores = new ARRAYS[job.dtype](square);
    const weights = new ARRAYS[job.dtype](square);
    const allowed = new Uint8Array(square);
    // With dropout, the weights that multiply the values are those it keeps.
    const drops = job.dropout && new Dropout(job.dropout, count, steps, positions, job.dtype);
    const kept = drops ? new ARRAYS[job.dtype](square) : weights;
    const [sb, sh, si, sj] = job.maskStrides;
    const line = (width) => ({ "ais": count * width * size, "aks": size, "bks": count * width * size, "bjs": size, "cs": count * width * size });
    for (let unit = start; unit < end; unit++) {
        const [b, h] = [Math.floor(unit / count), unit % count];
        // The scores: the query's rows times the key's as columns, rounded as stored.
        columns(job.k, b, h, keyDim, at.keys);
        pairs(exports, { "a": job.q + rowAt(b, 0, h, steps, keyDim) * size, "ais": count * keyDim * size, "aks": size, "b": at.keys, "bks": positions * size, "bjs": size, "c": at.scores, "cs": positions * size }, job, keyDim);
        scores.set(memory.subarray(index(at.scores), index(at.scores) + square));
        allowedPairs(mask, job.mask + b * sb + h * sh, si, sj, job, allowed);
        SOFTMAX[job.dtype](scores, weights, allowed, steps, positions);
        drops?.keep(b, h, weights, kept, gradient ? allowed : null);
        memory.set(kept, index(at.weights));
        if (!gradient) {
            // The weights times the values: each step's sum over the positions.
            productOf(exports, memory, { ...line(valueDim), "a": at.weights, "ais": positions * size, "b": job.v + rowAt(b, 0, h, positions, valueDim) * size, "c": job.out + rowAt(b, 0, h, steps, valueDim) * size },
                kept, positions, 1, steps, positions, valueDim);
            continue;
        }
        gradientOfHead(job, { exports, memory, size, round, at, index, rowAt, columns, line, weights, kept, drops, allowed, scores }, b, h);
    }
}

// attentionGrad's work on head h of sample b, once its weights are computed (and those dropout
// kept, in memory at `at.weights`): the scores' gradient, then the query's, the key's and the
// value's.
function gradientOfHead(job, { exports, memory, size, round, at, index, rowAt, columns, line, weights, kept, drops, allowed, scores }, b, h) {
    const { steps, positions, heads: count, keyDim, valueDim, sampleSizes: [querySize, keySize, valueSize] } = job;
    const sampleStart = b * (querySize + keySize + valueSize);
    const [queryStart, gradientStart] = [rowAt(b, 0, h, steps, keyDim), rowAt(b, 0, h, steps, valueDim)];
    const keyStart = rowAt(b, 0, h, positions, keyDim);
    // The gradient's rows times the value's as columns.
    columns(job.v, b, h, valueDim, at.values);
    pairs(exports, { "a": job.g + gradientStart * size, "ais": count * valueDim * size, "aks": size, "b": at.values, "bks": positions * size, "bjs": size, "c": at.products, "cs": positions * size }, job, valueDim);
    // The scores' gradient: w (g . v - g . o), each op rounding as it stores, 0 where hidden; in
    // `scores`, which softmax is done with, from the products (rounded as stored).
    const [g, o] = [index(job.g), index(job.o)];
    const square = steps * positions;
    scores.set(memory.subarray(index(at.products), index(at.products) + square));
    for (let i = 0; i < steps; i++) {
        const gAt = gradientStart + i * count * valueDim;
        let dot = 0;
        for (let d = 0; d < valueDim; d++) {
            dot += round(memory[g + gAt + d] * memory[o + gAt + d]);
        }
        dot = round(dot);
        const row = i * positions;
        if (drops === null) {
            for (let j = 0; j < positions; j++) {
                const pair = row + j;
                scores[pair] = allowed[pair] ? round(weights[pair] * round(scores[pair] - dot)) : 0;
            }
            continue;
        }
        // With dropout, g . v is that of the pairs kept, scaled, and 0 for those dropped.
        const { dropped, scale } = drops;
        for (let j = 0; j < positions; j++) {
            const pair = row + j;
            scores[pair] = allowed[pair] ? round(weights[pair] * round((dropped[pair] ? 0 : round(scores[pair] * scale)) - dot)) : 0;
        }
    }
    memory.set(scores, index(at.scoresGrad));
    const out = (start) => job.out + (sampleStart + start) * size;
    // The query's: each step's sum over the positions of the scores' gradient times the key.
    productOf(exports, memory, { ...line(keyDim), "a": at.scoresGrad, "ais": positions * size, "b": job.k + keyStart * size, "c": out(h * keyDim) },
        scores, positions, 1, steps, positions, keyDim);
    // The key's and the value's: each position's sums over the steps, of the scores' gradient
    // times the query, and of the weight times the gradient (both read transposed where they are).
    productOf(exports, memory, { ...line(keyDim), "a": at.scoresGrad, "ais": size, "aks": positions * size, "b": job.q + queryStart * size, "c": out(querySize + h * keyDim) },
        scores, 1, positions, positions, steps, keyDim);
    productOf(exports, memory, { ...line(valueDim), "a": at.weights, "ais": size, "aks": positions * size, "b": job.g + gradientStart * size, "c": out(querySize + keySize + h * valueDim) },
        kept, 1, positions, positions, steps, valueDim);
}
