// How the "wasm" products (products.js) read the operands of a matmulTransposed whose transposes
// are more than a matrix's two axes swapped: a batch of products of transposes, as attention's
// decomposition makes them (the queries [batch, steps, heads, size] as [batch, heads, steps, size]
// times the keys as [batch, heads, size, positions]: the decoding pass of a model whose heads are
// too wide for the attention kernels, GPT-2's), or a matrix applied to a transposed sequence. A
// transpose moves no value: element [.., i, k] of a transposed operand is at the sum of its
// indices times the strides of the axes they came from. So each product of the batch is the
// block functions' product, with its own strides for rows and columns, starting at an address of
// its own in a and b; where those starts follow one another at one step (a batch of one sample:
// a head after the other), the whole batch is one call, as an ordinary batch of products is.

import { sizeOf } from "../../../core/graph/shape.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";

// An operand as its transpose by `axes` (null: none) presents it: the transposed shape, and for
// each of its dimensions the step in elements between two neighbours along it, in the operand.
function view(shape, axes) {
    const strides = shape.map((_, axis) => sizeOf(shape.slice(axis + 1)));
    const order = axes === null ? shape.map((_, axis) => axis) : transposeAxes(axes, shape.length);
    return { "shape": order.map((axis) => shape[axis]), "strides": order.map((axis) => strides[axis]) };
}

/**
 * How a product of transposes reads its operands, for concrete shapes: as readingOf() of
 * products.js gives it, strides in elements. `lead` is null where product p starts at p * aStep
 * and p * bStep; otherwise { sizes, a, b }: the leading dimensions of the result that are not 1,
 * and each one's step in a and in b (see leadOffset()). Where b is a matrix, every matrix of a's
 * leading dimensions is a product with it.
 */
export function transposedReading(a, axesA, b, axesB) {
    const left = view(a, axesA);
    const right = view(b, axesB);
    const leading = left.shape.slice(0, -2);
    const kept = leading.map((_, dimension) => dimension).filter((dimension) => leading[dimension] !== 1);
    const sizes = kept.map((dimension) => leading[dimension]);
    const stepsOfA = kept.map((dimension) => left.strides[dimension]);
    const stepsOfB = kept.map((dimension) => (right.shape.length > 2 ? right.strides[dimension] : 0));
    // One step from a product to the next: each dimension's step is a whole turn of the next one's.
    const even = (steps) => steps.every((step, index) => index === steps.length - 1 || step === sizes[index + 1] * steps[index + 1]);
    const oneStep = even(stepsOfA) && even(stepsOfB);
    return {
        "count": sizeOf(leading), "rows": left.shape.at(-2), "inner": left.shape.at(-1), "columns": right.shape.at(-1),
        "ais": left.strides.at(-2), "aks": left.strides.at(-1), "bks": right.strides.at(-2), "bjs": right.strides.at(-1),
        "aStep": oneStep ? stepsOfA.at(-1) ?? 0 : 0, "bStep": oneStep ? stepsOfB.at(-1) ?? 0 : 0,
        "lead": oneStep ? null : { sizes, "a": stepsOfA, "b": stepsOfB }
    };
}

// Where product `p` of a batch starts in an operand: p's index along each leading dimension of
// `sizes` (the last counts fastest) times that dimension's step.
export function leadOffset(sizes, steps, p) {
    let offset = 0;
    let rest = p;
    for (let index = sizes.length - 1; index >= 0; index--) {
        const at = rest % sizes[index];
        offset += at * steps[index];
        rest = (rest - at) / sizes[index];
    }
    return offset;
}
