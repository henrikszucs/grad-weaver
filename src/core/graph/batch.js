// The batch dimension in a symbolic shape: BATCH (public: gw.ops.BATCH), and its multiples.
// Shape rules may copy it, but cannot calculate with it, with one exception: reshape may merge it
// with the dimensions behind it, [batch, 4, 3] into [batch * 4, 3], and split such a multiple
// again. Samples stay whole and in order: a multiple of the batch dimension holds the rows of one
// sample after another. Each multiple is one symbol, so that === compares dimensions as before.

export const BATCH = Symbol("gradweaver.batch");

const multiples = new Map([[1, BATCH]]);
const factors = new Map([[BATCH, 1]]);

// The batch dimension times `factor`, a positive whole number: BATCH itself for 1.
export function batchTimes(factor) {
    if (!Number.isSafeInteger(factor) || factor < 1) {
        throw new RangeError(`A multiple of the batch dimension needs a positive whole factor, but got ${String(factor)}.`);
    }
    let dimension = multiples.get(factor);
    if (dimension === undefined) {
        dimension = Symbol(`gradweaver.batch*${factor}`);
        multiples.set(factor, dimension);
        factors.set(dimension, factor);
    }
    return dimension;
}

// True for BATCH and its multiples.
export function isBatch(dimension) {
    return factors.has(dimension);
}

// How many times the batch dimension a batch dimension is: 1 for BATCH, 4 for batch * 4.
export function batchFactor(dimension) {
    return factors.get(dimension);
}

// True if a shape has a batch dimension.
export function hasBatch(shape) {
    return shape.some(isBatch);
}

// The number of batch dimensions in a shape. reshape, matmul and randomUniform allow at most one;
// broadcasting shapes with the batch dimension in different places can still give two.
export function batchCount(shape) {
    return shape.filter(isBatch).length;
}
