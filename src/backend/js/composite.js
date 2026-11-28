// "js" kernels of the composite ops (ops/definitions/composite.js). The reference of a composite
// op is its decomposition, so each kernel here does the same arithmetic as the decomposition, in
// the same order: it rounds to the dtype where the decomposition stores a value (Math.fround
// for float32), and it adds the elements of each sum in the order the reference reduceSum and
// reduceMean add them, in double precision. That keeps compiled steps bit-for-bit equal to the
// interpreter, while a kernel needs no buffer of the size of its input on the way.
//
// They handle float32 and float64, where every input has the result's dtype. Other dtypes are
// lowered to the decomposition by the compiler (see core/runtime/executable.js).

import { normalizeAxes, normalizeAxis, sizeOf } from "../../core/graph/shape.js";
import { stridesOf } from "../../ops/reference/util.js";
import { registerKernel } from "../kernels.js";

const DTYPES = ["float32", "float64"];

// What storing a value of the dtype does to a number.
const roundingOf = (dtype) => (dtype === "float32" ? Math.fround : (value) => value);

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

function compositeKernel(op, name, run) {
    registerKernel({
        op,
        "backend": "js",
        name,
        "dtypes": DTYPES,
        "cost": () => 0.25,
        "create": (node) => {
            const round = roundingOf(node.output.dtype);
            return { "run": (inputs, output) => run(inputs, output, node.attrs, round) };
        }
    });
}

// softmax and logSoftmax, one row along the axis at a time. Softmax: exp(x - largest), divided by
// the sum. Log-softmax: (x - largest) minus the log of the sum of their exps.
function alongRows(log) {
    return ([x], output, { axis }, round) => {
        const along = normalizeAxis(axis, x.shape.length);
        const length = x.shape[along];
        const inner = sizeOf(x.shape.slice(along + 1));
        const outer = sizeOf(x.shape.slice(0, along));
        const values = x.data;
        const result = output.data;
        for (let o = 0; o < outer; o++) {
            for (let j = 0; j < inner; j++) {
                const base = o * length * inner + j;
                // Math.max, as reduceMax: NaN wins, and +0 beats -0.
                let largest = -Infinity;
                for (let k = 0; k < length; k++) {
                    largest = Math.max(largest, values[base + k * inner]);
                }
                let sum = 0;
                for (let k = 0; k < length; k++) {
                    const at = base + k * inner;
                    const shifted = round(values[at] - largest);
                    const exp = round(Math.exp(shifted));
                    // Kept in the result for the last pass: what the decomposition keeps there.
                    result[at] = log ? shifted : exp;
                    sum += exp;
                }
                const total = round(sum);
                const logTotal = round(Math.log(total));
                for (let k = 0; k < length; k++) {
                    const at = base + k * inner;
                    result[at] = log ? round(result[at] - logTotal) : round(result[at] / total);
                }
            }
        }
        return result;
    };
}

compositeKernel("softmax", "js.softmax.rows", alongRows(false));
compositeKernel("logSoftmax", "js.logSoftmax.rows", alongRows(true));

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

// activation(x * kernel + bias), a row of the result at a time: the matrix product as
// js.matmul.rows adds it (in doubles, in the same order), rounded as matmul stores it, then the
// bias added and rounded as add stores it, then relu.
compositeKernel("dense", "js.dense.rows", ([x, kernel, bias], output, { activation }, round) => {
    const [rows, inner] = x.shape;
    const columns = kernel.shape[1];
    const sums = new Float64Array(columns);
    const result = output.data;
    const relu = activation === "relu";
    for (let i = 0; i < rows; i++) {
        sums.fill(0);
        for (let k = 0; k < inner; k++) {
            const scale = x.data[i * inner + k];
            const offset = k * columns;
            for (let j = 0; j < columns; j++) {
                sums[j] += scale * kernel.data[offset + j];
            }
        }
        for (let j = 0; j < columns; j++) {
            const value = round(round(sums[j]) + bias.data[j]);
            result[i * columns + j] = relu && value < 0 ? 0 : value;
        }
    }
    return result;
});

// quantizedMatmul, a row at a time: the codes' products added up as int32, as js.matmul.rows adds
// an int32 product (wrapping, in the same order); the sum converted to the result's dtype, times
// the row's scale, then the column's, each rounded as the decomposition's ops store it.
compositeKernel("quantizedMatmul", "js.quantizedMatmul.rows", ([a, aScale, b, bScale], output, attrs, round) => {
    const [rows, inner] = a.shape;
    const columns = b.shape[1];
    const sums = new Int32Array(columns);
    const result = output.data;
    const rowScale = (i) => aScale.data[aScale.data.length === 1 ? 0 : i];
    const columnScale = (j) => bScale.data[bScale.data.length === 1 ? 0 : j];
    for (let i = 0; i < rows; i++) {
        sums.fill(0);
        for (let k = 0; k < inner; k++) {
            const code = a.data[i * inner + k];
            const offset = k * columns;
            for (let j = 0; j < columns; j++) {
                sums[j] = (sums[j] + Math.imul(code, b.data[offset + j])) | 0;
            }
        }
        const scale = rowScale(i);
        for (let j = 0; j < columns; j++) {
            result[i * columns + j] = round(round(round(sums[j]) * scale) * columnScale(j));
        }
    }
    return result;
});
