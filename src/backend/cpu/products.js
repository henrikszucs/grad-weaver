// What the CPU backends' matrix products share ("js": js/kernels/matmul.js, "wasm":
// wasm/kernels/products.js): how a product of few rows is split among threads. Their jobs' units
// are rows, which a prediction of one sample has one of, so that it ran on one thread (cifar10's
// 3072 x 512 product took 0.6 ms on 8 threads as on 1: the inference-speed plan). Such a product's
// units are runs of columns of its rows instead. Each result element is still summed by one call
// in the order of its terms, so that the results are the same for any number of threads.

// The units a thread should have at least, for threads that finish early to take more.
const UNITS_PER_THREAD = 4;
// Runs of columns are multiples of the widest block of columns the kernels sum at once.
const BLOCK = 8;

/**
 * How to split a product of `rows` rows (of all its products) and `columns` columns among
 * `threads`: { chunks, width }, `chunks` runs of `width` columns to a row (the last may be
 * shorter); one chunk, the whole row, where the rows give every thread work, or there is one thread.
 */
export function columnChunks(rows, columns, threads) {
    const wanted = threads * UNITS_PER_THREAD;
    if (threads <= 1 || rows >= wanted || columns <= BLOCK) {
        return { "chunks": 1, "width": columns };
    }
    const chunks = Math.min(Math.ceil(columns / BLOCK), Math.ceil(wanted / Math.max(rows, 1)));
    const width = Math.ceil(columns / chunks / BLOCK) * BLOCK;
    return { "chunks": Math.ceil(columns / width), width };
}
