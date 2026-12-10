// The "js" kernel of reduceMaxGrad (the gradient of reduceMax), with its decomposition's arithmetic
// (see composite.js): in each group of x, an element that no other is larger than is one of the
// largest (1, else 0); the gradient of the group times that, rounded, divided by how many there
// are, rounded. The counts are whole numbers, exact in any order. x is walked a row at a time
// (groups.js): once to count each group's largest elements, once to share out its gradient.
// Where the first axis is kept (max pooling), its slices hold whole groups, and the device's
// threads share them.

import "../../../ops/definitions/index.js";
import { normalizeAxes } from "../../../core/graph/shape.js";
import { defineJob } from "../threads/jobs.js";
import { runJob } from "../threads/run.js";
import { compositeKernel } from "./composite.js";
import { roundingOf } from "./dtypes.js";
import { forEachRow, groupsOf, splitOf } from "./groups.js";

// The gradient of x's elements [from, to), whose groups are [first, first + count).
function shareGradient(x, y, g, result, shape, groups, round, first, count, from, to) {
    const { at, step } = groups.index;
    const counts = new Float64Array(count);
    forEachRow(shape, (start, end) => {
        for (let i = start, group = at(start) - first; i < end; i++, group += step) {
            counts[group] += y[first + group] > x[i] ? 0 : 1;
        }
    }, from, to);
    for (let group = 0; group < count; group++) {
        counts[group] = round(counts[group]);
    }
    forEachRow(shape, (start, end) => {
        for (let i = start, group = at(start) - first; i < end; i++, group += step) {
            result[i] = round(round(g[first + group] * (y[first + group] > x[i] ? 0 : 1)) / counts[group]);
        }
    }, from, to);
}

// Slices [start, end) of x along its first axis: { x, y, g, output, axes, dtype }.
defineJob("maxGrad", {
    "units": (job) => job.x.shape[0],
    "work": (job) => 16 * job.x.data.length,
    "run": (job, start, end) => {
        const { x } = job;
        const groups = groupsOf(x.shape, job.axes);
        const [perSlice, slice] = [groups.count / x.shape[0], x.data.length / x.shape[0]];
        shareGradient(x.data, job.y, job.g, job.output, x.shape, groups, roundingOf(job.dtype), start * perSlice, (end - start) * perSlice, start * slice, end * slice);
    }
});

compositeKernel("reduceMaxGrad", "js.reduceMaxGrad.groups", ([x, y, g], output, { axes }, round, device) => {
    const normalized = normalizeAxes(axes, x.shape.length);
    if (splitOf(x.shape, normalized) === "slices") {
        const job = { "x": { "data": x.data, "shape": x.shape }, "y": y.data, "g": g.data, "output": output.data, "axes": normalized, "dtype": output.dtype };
        return runJob(device, "maxGrad", job, output.data);
    }
    const groups = groupsOf(x.shape, normalized);
    shareGradient(x.data, y.data, g.data, output.data, x.shape, groups, round, 0, groups.count, 0, x.data.length);
    return output.data;
});
