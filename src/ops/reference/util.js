// Index helpers for the reference kernels, and the loops of the element-wise ones. Written for
// clarity, not speed.

import { normalizeAxis, sameShape, sizeOf } from "../../core/graph/shape.js";
import { allocate } from "./registry.js";

// True for the dtypes whose products and long sums do not fit a double exactly: 32-bit
// integers. Their kernels multiply with Math.imul and wrap sums as they go, which gives the
// exact result modulo 2^32, as integer hardware does.
export function wrapsAt32Bits(dtype) {
    return dtype === "int32" || dtype === "uint32";
}

// The sizes of [outer, along, inner] of a shape around an axis: the dimensions before it, the
// axis, and those after it. The kernels that work along one axis see a value so.
export function around(shape, axis) {
    const along = normalizeAxis(axis, shape.length);
    return [sizeOf(shape.slice(0, along)), shape[along], sizeOf(shape.slice(along + 1))];
}

// Distance in the flat data between neighbours along each dimension (row-major order).
export function stridesOf(shape) {
    const strides = new Array(shape.length);
    let step = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
        strides[i] = step;
        step *= shape[i];
    }
    return strides;
}

/**
 * Walks over every element of a tensor with the given shape, in row-major order, and records
 * an offset for each: the sum of `steps[d] * index[d]` over all dimensions d.
 * This one loop serves broadcasting, transposing and reducing; only the steps differ.
 */
export function offsetMap(shape, steps) {
    const rank = shape.length;
    const size = sizeOf(shape);
    const map = new Int32Array(size);
    const index = new Array(rank).fill(0);
    let offset = 0;
    for (let i = 0; i < size; i++) {
        map[i] = offset;
        // Advance the index like an odometer, keeping the offset in step.
        for (let d = rank - 1; d >= 0; d--) {
            index[d]++;
            offset += steps[d];
            if (index[d] < shape[d]) {
                break;
            }
            offset -= steps[d] * shape[d];
            index[d] = 0;
        }
    }
    return map;
}

// The steps that broadcast a tensor of shape `shape` to `resultShape`: its strides, and 0 along
// the dimensions it is repeated along (those it has not, or has once).
export function broadcastSteps(shape, resultShape) {
    const strides = stridesOf(shape);
    const lead = resultShape.length - shape.length;
    return resultShape.map((_, dimension) => (dimension < lead || shape[dimension - lead] === 1 ? 0 : strides[dimension - lead]));
}

// For a reduction of a tensor of shape `shape` over the axes in the Set `reduced`, the step in the
// result that moving one along each axis takes: 0 along a reduced axis (the same result element),
// the result's strides along the kept ones, whose row-major order numbers the results.
export function keptSteps(shape, reduced) {
    const strides = stridesOf(shape.filter((_, axis) => !reduced.has(axis)));
    let kept = 0;
    return shape.map((_, axis) => (reduced.has(axis) ? 0 : strides[kept++]));
}

// For each element of the broadcast result, the offset of the input element it comes from.
// Returns null when the shapes are equal and no mapping is needed.
export function broadcastMap(shape, resultShape) {
    if (sameShape(shape, resultShape)) {
        return null;
    }
    return offsetMap(resultShape, broadcastSteps(shape, resultShape));
}

// The kernel of an element-wise op of one input that calculates compute(x) for each element.
export function unary(compute) {
    return ([x], attrs, output) => {
        const result = allocate(output);
        for (let i = 0; i < result.length; i++) {
            result[i] = compute(x.data[i]);
        }
        return result;
    };
}

// The kernel of an element-wise op of two inputs, broadcast to the result's shape, that calculates
// compute(a, b) for each element.
export function binary(compute) {
    return ([a, b], attrs, output) => {
        const result = allocate(output);
        const mapA = broadcastMap(a.shape, output.shape);
        const mapB = broadcastMap(b.shape, output.shape);
        for (let i = 0; i < result.length; i++) {
            result[i] = compute(a.data[mapA ? mapA[i] : i], b.data[mapB ? mapB[i] : i]);
        }
        return result;
    };
}
