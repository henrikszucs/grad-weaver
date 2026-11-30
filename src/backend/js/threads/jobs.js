// The work that the threads of a CPU device share: the block loops of the products and the
// convolutions (kernels/blocks.js, conv-blocks.js, kernel-gradient.js), over a range of their
// units. A job is plain data (typed arrays, shapes, attributes), so that it can be posted to a
// thread; each kind says how many units a job has, how much work it is, and computes a range of
// units. Every result element belongs to one unit, which one thread computes in the reference's
// order: the results do not depend on how the units are shared. Kernel modules add kinds of their
// own (defineJob()), the "wasm" kernels among them, whose jobs call WebAssembly functions.

import { multiplyBlocks } from "../kernels/blocks.js";
import { convolveBlocks, transposeBlocks } from "../kernels/conv-blocks.js";
import { kernelGradientBlocks, kernelGradientUnits } from "../kernels/kernel-gradient.js";

// What dense and conv2dBias do after the sum (see put() in blocks.js): { bias, dtype, relu },
// with the rounding of the result's dtype.
function epilogueOf({ epilogue }) {
    if (epilogue === null) {
        return null;
    }
    return { "bias": epilogue.bias, "round": epilogue.dtype === "float32" ? Math.fround : (value) => value, "relu": epilogue.relu };
}

const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);

// For each kind: units(job), work(job) in multiply-adds (or what costs about as much), run(job,
// start, end), and `grain`, the units that belong together (a block of 4 rows). Kernel modules
// add kinds of their own with defineJob().
export const JOBS = {
    // `count` products of rows x inner times inner x columns (see multiplyBlocks()); product p
    // starts at aStart + p * aStep, bStart + p * bStep and start + p * resultStep. A unit is a row.
    "product": {
        "grain": 4,
        "units": (job) => job.count * job.rows,
        "work": (job) => job.count * job.rows * job.inner * job.columns,
        "run": (job, start, end) => {
            const epilogue = epilogueOf(job);
            for (let unit = start; unit < end;) {
                const p = Math.floor(unit / job.rows);
                const rowStart = unit - p * job.rows;
                const rowEnd = Math.min(job.rows, rowStart + end - unit);
                multiplyBlocks(job.a, job.aStart + p * job.aStep, job.ais, job.aks, job.b, job.bStart + p * job.bStep, job.bks, job.bjs,
                    job.result, job.start + p * job.resultStep, job.rows, job.inner, job.columns, epilogue, rowStart, rowEnd);
                unit += rowEnd - rowStart;
            }
        }
    },
    // conv2d: { x, kernel, output: { data, shape }, attrs, epilogue }. A unit is a result row.
    "convolve": {
        "grain": 1,
        "units": (job) => job.output.shape[0] * job.output.shape[1],
        "work": (job) => sizeOf(job.output.shape) * sizeOf(job.kernel.shape.slice(0, 3)),
        "run": (job, start, end) => convolveBlocks(job.x, job.kernel, job.output, job.attrs, epilogueOf(job), start, end)
    },
    // conv2dTranspose: { x, kernel, output, attrs }. A unit is a result row.
    "transpose": {
        "grain": 1,
        "units": (job) => job.output.shape[0] * job.output.shape[1],
        "work": (job) => sizeOf(job.output.shape) * job.kernel.shape[0] * job.kernel.shape[1] * job.kernel.shape[3],
        "run": (job, start, end) => transposeBlocks(job.x, job.kernel, job.output, job.attrs, start, end)
    },
    // conv2dKernelGradient: { x, gradient, output, attrs }. A unit is a tap's block of 4 input
    // channels.
    "kernelGradient": {
        "grain": 1,
        "units": (job) => kernelGradientUnits(job.x, job.attrs),
        "work": (job) => sizeOf(job.gradient.shape) * job.attrs.size[0] * job.attrs.size[1] * job.x.shape[3],
        "run": (job, start, end) => kernelGradientBlocks(job.x, job.gradient, job.output, job.attrs, start, end)
    }
};

/**
 * Adds a kind of job: { units(job), work(job), run(job, start, end, thread), grain }. `thread` is
 * the index of the thread that runs the units, 0 for the calling one, for scratch memory of its own.
 */
export function defineJob(kind, { units, work, run, grain = 1 }) {
    if (Object.hasOwn(JOBS, kind)) {
        throw new Error(`There is already a kind of job "${kind}".`);
    }
    JOBS[kind] = { units, work, run, grain };
}

/**
 * What a pool has shared with its threads once, rather than with every job (pool.js share()), by
 * key: on a worker, the values the calling thread sent (the "wasm" device's memory and modules).
 */
export const SHARED = new Map();

// What storing a value of a float dtype does, for kernels that round as their decompositions store.
export const roundingOf = (dtype) => (dtype === "float32" ? Math.fround : (value) => value);
