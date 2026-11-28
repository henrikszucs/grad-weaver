// "js" kernels of the composite ops of normalization (ops/definitions/composite/normalize.js):
// variance, normalize and normalizeGrad. Each works on the groups of a reduction over the axes,
// with means and variances calculated as the decompositions calculate them (see composite.js).

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { compositeKernel } from "./composite.js";

/**
 * For element i of a tensor of `shape`, in row-major order, the index into another tensor that
 * moves `steps[d]` elements along each dimension d (0 where it does not vary): the group of a
 * reduction, or the element of a broadcast operand.
 */
function indexer(shape, steps) {
    const strides = stridesOf(shape);
    if (shape.every((size, dimension) => size <= 1 || steps[dimension] === strides[dimension])) {
        return (i) => i;
    }
    const terms = shape.map((size, dimension) => [strides[dimension], size, steps[dimension]]).filter(([, size, step]) => step !== 0 && size > 1);
    if (terms.length === 0) {
        return () => 0;
    }
    if (terms.length === 1) {
        const [[stride, size, step]] = terms;
        return (i) => (Math.floor(i / stride) % size) * step;
    }
    return (i) => {
        let index = 0;
        for (const [stride, size, step] of terms) {
            index += (Math.floor(i / stride) % size) * step;
        }
        return index;
    };
}

// The steps that broadcast a tensor of shape `shape` to `resultShape`: 0 along the dimensions
// it is repeated along.
function broadcastSteps(shape, resultShape) {
    const strides = stridesOf(shape);
    const lead = resultShape.length - shape.length;
    return resultShape.map((_, dimension) => (dimension < lead || shape[dimension - lead] === 1 ? 0 : strides[dimension - lead]));
}

// The groups of a reduction over `axes`: their number, how many elements each has, and the
// group of each element (numbered in row-major order of the axes that are kept).
function groupsOf(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const keptShape = shape.filter((_, axis) => !reduced.has(axis));
    const keptStrides = stridesOf(keptShape);
    let kept = 0;
    const steps = shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++]));
    return {
        "count": sizeOf(keptShape),
        "size": sizeOf(shape.filter((_, axis) => reduced.has(axis))),
        "of": indexer(shape, steps)
    };
}

// The mean of each group, as reduceMean stores it.
function meansOf(x, groups, round) {
    const sums = new Float64Array(groups.count);
    for (let i = 0; i < x.length; i++) {
        sums[groups.of(i)] += x[i];
    }
    for (let g = 0; g < sums.length; g++) {
        sums[g] = round(sums[g] / groups.size);
    }
    return sums;
}

// The variance of each group, as the decomposition calculates it: the mean of the rounded
// squares of the rounded distances from the mean.
function variancesOf(x, groups, means, round) {
    const sums = new Float64Array(groups.count);
    for (let i = 0; i < x.length; i++) {
        const deviation = round(x[i] - means[groups.of(i)]);
        sums[groups.of(i)] += round(deviation * deviation);
    }
    for (let g = 0; g < sums.length; g++) {
        sums[g] = round(sums[g] / groups.size);
    }
    return sums;
}

compositeKernel("variance", "js.variance.groups", ([x], output, { axes }, round) => {
    const groups = groupsOf(x.shape, axes);
    const variances = variancesOf(x.data, groups, meansOf(x.data, groups, round), round);
    output.data.set(variances);
    return output.data;
});

// (x - mean) / sqrt(variance + epsilon) * scale + offset.
compositeKernel("normalize", "js.normalize.groups", ([x, scale, offset], output, { axes, epsilon }, round) => {
    const groups = groupsOf(x.shape, axes);
    const values = x.data;
    const means = meansOf(values, groups, round);
    const deviations = variancesOf(values, groups, means, round);
    const small = round(epsilon);
    for (let g = 0; g < deviations.length; g++) {
        deviations[g] = round(Math.sqrt(round(deviations[g] + small)));
    }
    const scaleAt = indexer(x.shape, broadcastSteps(scale.shape, x.shape));
    const offsetAt = indexer(x.shape, broadcastSteps(offset.shape, x.shape));
    const result = output.data;
    for (let i = 0; i < values.length; i++) {
        const g = groups.of(i);
        const normalized = round(round(values[i] - means[g]) / deviations[g]);
        result[i] = round(round(normalized * scale.data[scaleAt(i)]) + offset.data[offsetAt(i)]);
    }
    return result;
});

// (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient * scale and y the
// normalized x. The mean and variance of x come in, broadcast to x.
compositeKernel("normalizeGrad", "js.normalizeGrad.groups", ([x, scale, gradient, mean, variance], output, { axes, epsilon }, round) => {
    const groups = groupsOf(x.shape, axes);
    const values = x.data;
    const small = round(epsilon);
    const meanAt = indexer(x.shape, broadcastSteps(mean.shape, x.shape));
    const varianceAt = indexer(x.shape, broadcastSteps(variance.shape, x.shape));
    const scaleAt = indexer(x.shape, broadcastSteps(scale.shape, x.shape));
    const reciprocalAt = (i) => round(1 / round(Math.sqrt(round(variance.data[varianceAt(i)] + small))));
    const normalizedAt = (i) => round(round(values[i] - mean.data[meanAt(i)]) * reciprocalAt(i));
    const scaledAt = (i) => round(gradient.data[i] * scale.data[scaleAt(i)]);
    const sumsH = new Float64Array(groups.count);
    const sumsHY = new Float64Array(groups.count);
    for (let i = 0; i < values.length; i++) {
        const g = groups.of(i);
        const h = scaledAt(i);
        sumsH[g] += h;
        sumsHY[g] += round(h * normalizedAt(i));
    }
    for (let g = 0; g < sumsH.length; g++) {
        sumsH[g] = round(sumsH[g] / groups.size);
        sumsHY[g] = round(sumsHY[g] / groups.size);
    }
    const result = output.data;
    for (let i = 0; i < values.length; i++) {
        const g = groups.of(i);
        const h = scaledAt(i);
        result[i] = round(reciprocalAt(i) * round(round(h - sumsH[g]) - round(normalizedAt(i) * sumsHY[g])));
    }
    return result;
});
