// "js" kernels of the composite ops of normalization (ops/definitions/composite/normalize.js):
// variance, normalize and normalizeGrad. Each works on the groups of a reduction over the axes,
// with means and variances calculated as the decompositions calculate them (see composite.js),
// walking x a row at a time (groups.js).

import "../../../ops/definitions/index.js";
import { compositeKernel } from "./composite.js";
import { broadcastSteps, forEachRow, groupsOf, indexer } from "./groups.js";

// The mean of each group, as reduceMean stores it.
function meansOf(x, shape, groups, round) {
    const sums = new Float64Array(groups.count);
    const { at, step } = groups.index;
    forEachRow(shape, (start, end) => {
        for (let i = start, g = at(start); i < end; i++, g += step) {
            sums[g] += x[i];
        }
    });
    for (let g = 0; g < sums.length; g++) {
        sums[g] = round(sums[g] / groups.size);
    }
    return sums;
}

// The variance of each group, as the decomposition calculates it: the mean of the rounded
// squares of the rounded distances from the mean.
function variancesOf(x, shape, groups, means, round) {
    const sums = new Float64Array(groups.count);
    const { at, step } = groups.index;
    forEachRow(shape, (start, end) => {
        for (let i = start, g = at(start); i < end; i++, g += step) {
            const deviation = round(x[i] - means[g]);
            sums[g] += round(deviation * deviation);
        }
    });
    for (let g = 0; g < sums.length; g++) {
        sums[g] = round(sums[g] / groups.size);
    }
    return sums;
}

compositeKernel("variance", "js.variance.groups", ([x], output, { axes }, round) => {
    const groups = groupsOf(x.shape, axes);
    const variances = variancesOf(x.data, x.shape, groups, meansOf(x.data, x.shape, groups, round), round);
    output.data.set(variances);
    return output.data;
});

// (x - mean) / sqrt(variance + epsilon) * scale + offset.
compositeKernel("normalize", "js.normalize.groups", ([x, scale, offset], output, { axes, epsilon }, round) => {
    const groups = groupsOf(x.shape, axes);
    const values = x.data;
    const means = meansOf(values, x.shape, groups, round);
    const deviations = variancesOf(values, x.shape, groups, means, round);
    const small = round(epsilon);
    for (let g = 0; g < deviations.length; g++) {
        deviations[g] = round(Math.sqrt(round(deviations[g] + small)));
    }
    const group = groups.index;
    const scaleIndex = indexer(x.shape, broadcastSteps(scale.shape, x.shape));
    const offsetIndex = indexer(x.shape, broadcastSteps(offset.shape, x.shape));
    const result = output.data;
    forEachRow(x.shape, (start, end) => {
        for (let i = start, g = group.at(start), s = scaleIndex.at(start), o = offsetIndex.at(start); i < end; i++, g += group.step, s += scaleIndex.step, o += offsetIndex.step) {
            const normalized = round(round(values[i] - means[g]) / deviations[g]);
            result[i] = round(round(normalized * scale.data[s]) + offset.data[o]);
        }
    });
    return result;
});

// (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient * scale and y the
// normalized x. The mean and variance of x come in, broadcast to x.
compositeKernel("normalizeGrad", "js.normalizeGrad.groups", ([x, scale, gradient, mean, variance], output, { axes, epsilon }, round) => {
    const groups = groupsOf(x.shape, axes);
    const values = x.data;
    const small = round(epsilon);
    const group = groups.index;
    const meanIndex = indexer(x.shape, broadcastSteps(mean.shape, x.shape));
    const varianceIndex = indexer(x.shape, broadcastSteps(variance.shape, x.shape));
    const scaleIndex = indexer(x.shape, broadcastSteps(scale.shape, x.shape));
    // 1 / sqrt(variance + epsilon), once for each element of the variance.
    const reciprocals = Float64Array.from(variance.data, (value) => round(1 / round(Math.sqrt(round(value + small)))));
    const sumsH = new Float64Array(groups.count);
    const sumsHY = new Float64Array(groups.count);
    // Calls visit(i, g, h, y, reciprocal) for each element, in order.
    const each = (visit) => forEachRow(x.shape, (start, end) => {
        for (let i = start, g = group.at(start), m = meanIndex.at(start), v = varianceIndex.at(start), s = scaleIndex.at(start); i < end;
            i++, g += group.step, m += meanIndex.step, v += varianceIndex.step, s += scaleIndex.step) {
            const h = round(gradient.data[i] * scale.data[s]);
            const y = round(round(values[i] - mean.data[m]) * reciprocals[v]);
            visit(i, g, h, y, reciprocals[v]);
        }
    });
    each((i, g, h, y) => {
        sumsH[g] += h;
        sumsHY[g] += round(h * y);
    });
    for (let g = 0; g < sumsH.length; g++) {
        sumsH[g] = round(sumsH[g] / groups.size);
        sumsHY[g] = round(sumsHY[g] / groups.size);
    }
    const result = output.data;
    each((i, g, h, y, reciprocal) => {
        result[i] = round(reciprocal * round(round(h - sumsH[g]) - round(y * sumsHY[g])));
    });
    return result;
});
