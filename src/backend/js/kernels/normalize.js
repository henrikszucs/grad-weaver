// "js" kernels of the composite ops of normalization (ops/definitions/composite/normalize.js):
// variance, normalize and normalizeGrad. Each works on the groups of a reduction over the axes,
// with means and variances calculated as the decompositions calculate them (see composite.js),
// walking x a row at a time (groups.js). Where the first axis is kept (layer normalization), its
// slices hold whole groups, and the device's threads share them.

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { defineJob } from "../threads/jobs.js";
import { runJob } from "../threads/run.js";
import { compositeKernel } from "./composite.js";
import { roundingOf } from "./dtypes.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { forEachRow, groupsOf, indexer, splitOf } from "./groups.js";

// A part of the work: the groups [first, first + count) and x's elements [from, to) that hold them.
const whole = (groups, size) => ({ "first": 0, "count": groups.count, "from": 0, "to": size });
function slicesOf(shape, groups, start, end) {
    const [perSlice, slice] = [groups.count / shape[0], sizeOf(shape) / shape[0]];
    return { "first": start * perSlice, "count": (end - start) * perSlice, "from": start * slice, "to": end * slice };
}

// The mean of each group of the part, as reduceMean stores it.
function meansOf(x, shape, groups, round, { first, count, from, to }) {
    const sums = new Float64Array(count);
    const { at, step } = groups.index;
    forEachRow(shape, (start, end) => {
        for (let i = start, g = at(start) - first; i < end; i++, g += step) {
            sums[g] += x[i];
        }
    }, from, to);
    for (let g = 0; g < count; g++) {
        sums[g] = round(sums[g] / groups.size);
    }
    return sums;
}

// The variance of each group of the part, as the decomposition calculates it: the mean of the
// rounded squares of the rounded distances from the mean.
function variancesOf(x, shape, groups, means, round, { first, count, from, to }) {
    const sums = new Float64Array(count);
    const { at, step } = groups.index;
    forEachRow(shape, (start, end) => {
        for (let i = start, g = at(start) - first; i < end; i++, g += step) {
            const deviation = round(x[i] - means[g]);
            sums[g] += round(deviation * deviation);
        }
    }, from, to);
    for (let g = 0; g < count; g++) {
        sums[g] = round(sums[g] / groups.size);
    }
    return sums;
}

function variance({ x, output, round, groups, part }) {
    output.set(variancesOf(x.data, x.shape, groups, meansOf(x.data, x.shape, groups, round, part), round, part), part.first);
}

// (x - mean) / sqrt(variance + epsilon) * scale + offset.
function normalize({ x, scale, offset, output, epsilon, round, groups, part }) {
    const values = x.data;
    const means = meansOf(values, x.shape, groups, round, part);
    const deviations = variancesOf(values, x.shape, groups, means, round, part);
    const small = round(epsilon);
    for (let g = 0; g < deviations.length; g++) {
        deviations[g] = round(Math.sqrt(round(deviations[g] + small)));
    }
    const group = groups.index;
    const scaleIndex = indexer(x.shape, broadcastSteps(scale.shape, x.shape));
    const offsetIndex = indexer(x.shape, broadcastSteps(offset.shape, x.shape));
    forEachRow(x.shape, (start, end) => {
        for (let i = start, g = group.at(start) - part.first, s = scaleIndex.at(start), o = offsetIndex.at(start); i < end; i++, g += group.step, s += scaleIndex.step, o += offsetIndex.step) {
            const normalized = round(round(values[i] - means[g]) / deviations[g]);
            output[i] = round(round(normalized * scale.data[s]) + offset.data[o]);
        }
    }, part.from, part.to);
}

// (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient * scale and y the
// normalized x. The mean and variance of x come in, broadcast to x.
function normalizeGrad({ x, scale, gradient, mean, variance: deviation, output, epsilon, round, groups, part }) {
    const values = x.data;
    const small = round(epsilon);
    const group = groups.index;
    const meanIndex = indexer(x.shape, broadcastSteps(mean.shape, x.shape));
    const varianceIndex = indexer(x.shape, broadcastSteps(deviation.shape, x.shape));
    const scaleIndex = indexer(x.shape, broadcastSteps(scale.shape, x.shape));
    // 1 / sqrt(variance + epsilon), once for each element of the variance.
    const reciprocals = Float64Array.from(deviation.data, (value) => round(1 / round(Math.sqrt(round(value + small)))));
    const sumsH = new Float64Array(part.count);
    const sumsHY = new Float64Array(part.count);
    // Calls visit(i, g, h, y, reciprocal) for each element of the part, in order.
    const each = (visit) => forEachRow(x.shape, (start, end) => {
        for (let i = start, g = group.at(start) - part.first, m = meanIndex.at(start), v = varianceIndex.at(start), s = scaleIndex.at(start); i < end;
            i++, g += group.step, m += meanIndex.step, v += varianceIndex.step, s += scaleIndex.step) {
            const h = round(gradient.data[i] * scale.data[s]);
            const y = round(round(values[i] - mean.data[m]) * reciprocals[v]);
            visit(i, g, h, y, reciprocals[v]);
        }
    }, part.from, part.to);
    each((i, g, h, y) => {
        sumsH[g] += h;
        sumsHY[g] += round(h * y);
    });
    for (let g = 0; g < part.count; g++) {
        sumsH[g] = round(sumsH[g] / groups.size);
        sumsHY[g] = round(sumsHY[g] / groups.size);
    }
    each((i, g, h, y, reciprocal) => {
        output[i] = round(reciprocal * round(round(h - sumsH[g]) - round(y * sumsHY[g])));
    });
}

// Each kernel: its computation of a part, how many of an element's operations it costs, and its
// operands by name.
const KERNELS = [
    ["variance", "js.variance.groups", variance, 8, ["x"]],
    ["normalize", "js.normalize.groups", normalize, 32, ["x", "scale", "offset"]],
    ["normalizeGrad", "js.normalizeGrad.groups", normalizeGrad, 64, ["x", "scale", "gradient", "mean", "variance"]]
];

for (const [op, name, compute, cost, operands] of KERNELS) {
    // Slices [start, end) of x along its first axis: the operands { data, shape }, output, axes,
    // epsilon and dtype.
    defineJob(op, {
        "units": (job) => job.x.shape[0],
        "work": (job) => cost * job.x.data.length,
        "run": (job, start, end) => {
            const groups = groupsOf(job.x.shape, job.axes);
            compute({ ...job, "round": roundingOf(job.dtype), groups, "part": slicesOf(job.x.shape, groups, start, end) });
        }
    });
    compositeKernel(op, name, (inputs, output, { axes, epsilon = 0 }, round, device) => {
        const named = Object.fromEntries(operands.map((operand, index) => [operand, { "data": inputs[index].data, "shape": inputs[index].shape }]));
        const normalized = normalizeAxes(axes, inputs[0].shape.length);
        if (splitOf(inputs[0].shape, normalized) === "slices") {
            return runJob(device, op, { ...named, "output": output.data, "axes": normalized, epsilon, "dtype": output.dtype }, output.data);
        }
        const groups = groupsOf(inputs[0].shape, normalized);
        compute({ ...named, "output": output.data, epsilon, round, groups, "part": whole(groups, inputs[0].data.length) });
        return output.data;
    });
}
