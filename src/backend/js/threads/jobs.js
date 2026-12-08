// The work that the threads of a CPU device share, by kind: each kernel module that shares its
// work defines its kinds with defineJob() (the products in kernels/matmul.js, the convolutions in
// kernels/conv.js, the "wasm" kernels, whose jobs call WebAssembly functions, ...). A job is plain
// data (typed arrays, shapes, attributes, addresses), so that it can be posted to a thread, and
// names no dtype that is not built in: a worker does not know those the calling thread defined
// (codebooks, formats named by class), so a kernel finds what it needs of one first; each
// kind says how many units a job has, how much work it is, and computes a range of units. Every
// result element belongs to one unit, which one thread computes in the reference's order: the
// results do not depend on how the units are shared. A worker loads every kernel module
// (worker.js), so it knows every kind.

// For each kind: units(job), work(job) in multiply-adds (or what costs about as much), run(job,
// start, end, thread), and `grain`, the units that belong together (a block of 4 rows).
export const JOBS = {};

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
