// The loops of the "wasm" kernels of attention and attentionGrad (attention.js), over a range of
// units, each a head of a sample, as the "js" kernels' (backend/js/kernels/attention-heads.js),
// whose arithmetic they do step for step: a head's products (its scores, the weights times the
// values, and the gradient's products) in WebAssembly, with the products' functions (products.js
// multiply()), each element's terms in the order the "js" loops add them, in doubles from +0,
// rounded once; softmax and the scores' gradient in JavaScript, as the "js" kernels compute them,
// with Math.exp, as the reference does. So the results are the "js" kernels', bit for bit.
//
// Each thread has scratch memory of its own in the device's memory, for what the products read
// and write: the head's key (and value) as columns, [size][positions], its scores and weights,
// and the gradient's products and scores' gradient, [steps][positions], in the dtype. The
// JavaScript loops work on float64 arrays of their own, which a native copy fills from the
// memory and gives back to it (exactly, since the values are the dtype's): a loop that read the
// memory directly would see float32 and float64 arrays, and run at half the speed.

import { MASKED } from "../../../ops/definitions/composite/attention.js";
import { roundingOf } from "../../js/threads/jobs.js";
import { bufferOf, exportsOf } from "../threads.js";
import { multiply } from "./products.js";

const ARRAYS = { "float32": Float32Array, "float64": Float64Array };

// The parts of a thread's scratch memory: [name, elements].
export function scratchParts({ steps, positions, keyDim, valueDim }, gradient) {
    const square = steps * positions;
    const parts = [["keys", keyDim * positions], ["scores", square], ["weights", square]];
    return gradient ? [...parts, ["values", valueDim * positions], ["products", square], ["scoresGrad", square]] : parts;
}

/**
 * The heads [start, end) of a job (attention.js) on thread `thread`: attention's (`gradient`
 * false) or attentionGrad's.
 */
export function heads(job, start, end, thread, gradient) {
    const { steps, positions, heads: count, keyDim, valueDim, causal } = job;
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
    const scores = new Float64Array(square);
    const weights = new Float64Array(square);
    const allowed = new Uint8Array(square);
    const [sb, sh, si, sj] = job.maskStrides;
    const line = (width) => ({ "ais": count * width * size, "aks": size, "bks": count * width * size, "bjs": size, "cs": count * width * size });
    for (let unit = start; unit < end; unit++) {
        const [b, h] = [Math.floor(unit / count), unit % count];
        // The scores: the query's rows times the key's as columns, rounded as stored.
        columns(job.k, b, h, keyDim, at.keys);
        multiply(exports, { "a": job.q + rowAt(b, 0, h, steps, keyDim) * size, "ais": count * keyDim * size, "aks": size, "b": at.keys, "bks": positions * size, "bjs": size, "c": at.scores, "cs": positions * size }, steps, keyDim, positions);
        scores.set(memory.subarray(index(at.scores), index(at.scores) + square));
        softmax(scores, mask, job.mask + b * sb + h * sh, si, sj, job, round, weights, allowed);
        memory.set(weights, index(at.weights));
        if (!gradient) {
            // The weights times the values: each step's sum over the positions.
            multiply(exports, { ...line(valueDim), "a": at.weights, "ais": positions * size, "b": job.v + rowAt(b, 0, h, positions, valueDim) * size, "c": job.out + rowAt(b, 0, h, steps, valueDim) * size }, steps, positions, valueDim);
            continue;
        }
        gradientOfHead(job, { exports, memory, size, round, at, index, rowAt, columns, line, weights, allowed, scores }, b, h);
    }
}

/**
 * softmax over a head's scores, as the "js" kernels' Heads.compute(): `scores` holds the products'
 * scores (rounded as stored), and gets MASKED where the mask (bools from byte `maskAt`, `si` and
 * `sj` apart) or the causal mask hides a pair, where `allowed` gets 0; the weights go to `weights`.
 */
function softmax(scores, mask, maskAt, si, sj, { steps, positions, causal }, round, weights, allowed) {
    for (let i = 0; i < steps; i++) {
        const seen = causal ? Math.min(positions, i + 1) : positions;
        const maskRow = maskAt + i * si;
        const row = i * positions;
        let largest = -Infinity;
        for (let j = 0; j < positions; j++) {
            const kept = j < seen && mask[maskRow + j * sj] !== 0;
            const score = kept ? scores[row + j] : MASKED;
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

// attentionGrad's work on head h of sample b, once its weights are computed: the scores' gradient,
// then the query's, the key's and the value's.
function gradientOfHead(job, { exports, memory, size, round, at, index, rowAt, columns, line, weights, allowed, scores }, b, h) {
    const { steps, positions, heads: count, keyDim, valueDim, sampleSizes: [querySize, keySize, valueSize] } = job;
    const sampleStart = b * (querySize + keySize + valueSize);
    const [queryStart, gradientStart] = [rowAt(b, 0, h, steps, keyDim), rowAt(b, 0, h, steps, valueDim)];
    const keyStart = rowAt(b, 0, h, positions, keyDim);
    // The gradient's rows times the value's as columns.
    columns(job.v, b, h, valueDim, at.values);
    multiply(exports, { "a": job.g + gradientStart * size, "ais": count * valueDim * size, "aks": size, "b": at.values, "bks": positions * size, "bjs": size, "c": at.products, "cs": positions * size }, steps, valueDim, positions);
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
        for (let j = 0; j < positions; j++) {
            const pair = row + j;
            scores[pair] = allowed[pair] ? round(weights[pair] * round(scores[pair] - dot)) : 0;
        }
    }
    memory.set(scores, index(at.scoresGrad));
    const out = (start) => job.out + (sampleStart + start) * size;
    // The query's: each step's sum over the positions of the scores' gradient times the key.
    multiply(exports, { ...line(keyDim), "a": at.scoresGrad, "ais": positions * size, "b": job.k + keyStart * size, "c": out(h * keyDim) }, steps, positions, keyDim);
    // The key's and the value's: each position's sums over the steps, of the scores' gradient
    // times the query, and of the weight times the gradient (both read transposed where they are).
    multiply(exports, { ...line(keyDim), "a": at.scoresGrad, "ais": size, "aks": positions * size, "b": job.q + queryStart * size, "c": out(querySize + h * keyDim) }, positions, steps, keyDim);
    multiply(exports, { ...line(valueDim), "a": at.weights, "ais": size, "aks": positions * size, "b": job.g + gradientStart * size, "c": out(querySize + keySize + h * valueDim) }, positions, steps, valueDim);
}
