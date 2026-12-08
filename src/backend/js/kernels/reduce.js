// "js" kernels of the reductions reduceSum, reduceMean and reduceMax, with the reference's
// arithmetic (ops/reference/reduce.js): each result element combines its elements of x in the
// order they are in x, in doubles, sums of 32-bit integers wrapping as they go. The reference
// first maps every element of x to its result element; these walk x a row at a time instead
// (groups.js). Where threads can share a reduction (splitOf()), it is a job of slices or columns,
// which the device's threads share when it has several. The results are bit for bit the
// reference's.

import { getDType, integerRange } from "../../../core/dtype/index.js";
import { normalizeAxes } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { generalDTypes } from "./dtypes.js";
import { defineJob } from "../threads/jobs.js";
import { runJob } from "../threads/run.js";
import { forEachRow, groupsOf, splitOf } from "./groups.js";

// The dtype's smallest value, where reduceMax starts, which is also the result of a group of none.
function smallestOf(dtype) {
    const { kind } = getDType(dtype);
    return kind === "float" ? -Infinity : (kind === "int" ? integerRange(dtype).smallest : 0);
}

/**
 * The groups [first, first + totals.length) of a reduction ("sum", "mean", "max") into `totals`,
 * combining x's elements [from, to) (whole slices along its first axis, which hold these groups
 * whole) in their order.
 */
function reduceGroups(x, shape, groups, op, dtype, totals, first, from, to) {
    const { at, step } = groups.index;
    if (op === "max") {
        totals.fill(smallestOf(dtype));
        // Math.max: NaN wins, and +0 is larger than -0.
        forEachRow(shape, (rowStart, rowEnd) => {
            for (let i = rowStart, g = at(rowStart) - first; i < rowEnd; i++, g += step) {
                totals[g] = Math.max(totals[g], x[i]);
            }
        }, from, to);
        return;
    }
    totals.fill(0);
    if (op === "sum" && wrapsAt32Bits(dtype)) {
        forEachRow(shape, (rowStart, rowEnd) => {
            for (let i = rowStart, g = at(rowStart) - first; i < rowEnd; i++, g += step) {
                totals[g] = (totals[g] + x[i]) | 0;
            }
        }, from, to);
    } else {
        forEachRow(shape, (rowStart, rowEnd) => {
            for (let i = rowStart, g = at(rowStart) - first; i < rowEnd; i++, g += step) {
                totals[g] += x[i];
            }
        }, from, to);
    }
    if (op === "mean") {
        for (let g = 0; g < totals.length; g++) {
            totals[g] /= groups.size;
        }
    }
}

/**
 * The same where only leading axes are reduced: x is rows of `columns` elements, group c is column
 * c, and the groups [first, first + totals.length) take their column of each row in turn.
 */
function reduceColumns(x, columns, size, op, dtype, totals, first) {
    const count = totals.length;
    if (op === "max") {
        totals.fill(smallestOf(dtype));
        for (let row = first; row < x.length; row += columns) {
            for (let c = 0; c < count; c++) {
                totals[c] = Math.max(totals[c], x[row + c]);
            }
        }
        return;
    }
    totals.fill(0);
    const wrapped = op === "sum" && wrapsAt32Bits(dtype);
    for (let row = first; row < x.length; row += columns) {
        if (wrapped) {
            for (let c = 0; c < count; c++) {
                totals[c] = (totals[c] + x[row + c]) | 0;
            }
        } else {
            for (let c = 0; c < count; c++) {
                totals[c] += x[row + c];
            }
        }
    }
    if (op === "mean") {
        for (let c = 0; c < count; c++) {
            totals[c] /= size;
        }
    }
}

// A reduction's units: the slices of x along its first axis, or its groups (columns).
const unitsOf = ({ x, split, count }) => (split === "slices" ? x.shape[0] : count);

// A reduction of units [start, end) into output: { op, x, axes, dtype, split, count, output }. A
// unit is a slice of x along its first axis, or a column.
defineJob("reduce", {
    "units": unitsOf,
    "work": (job) => 4 * job.x.data.length,
    "run": (job, start, end) => {
        const { x, split, op, dtype } = job;
        const groups = groupsOf(x.shape, job.axes);
        if (split === "columns") {
            const totals = new Float64Array(end - start);
            reduceColumns(x.data, groups.count, groups.size, op, dtype, totals, start);
            job.output.set(totals, start);
            return;
        }
        const perSlice = groups.count / x.shape[0];
        const slice = x.data.length / x.shape[0];
        const totals = new Float64Array((end - start) * perSlice);
        reduceGroups(x.data, x.shape, groups, op, dtype, totals, start * perSlice, start * slice, end * slice);
        job.output.set(totals, start * perSlice);
    }
});

// A reduction kernel of `op` ("sum", "mean", "max").
function reductionKernel(name, op) {
    registerKernel({
        "op": name,
        "backend": "js",
        "name": `js.${name}.rows`,
        "dtypes": generalDTypes,
        "cost": () => 0.25,
        "create": (node, device) => ({
            "run": ([x], output) => {
                const axes = normalizeAxes(node.attrs.axes, x.shape.length);
                const split = splitOf(x.shape, axes);
                const groups = groupsOf(x.shape, axes);
                if (split === null) {
                    const totals = new Float64Array(groups.count);
                    reduceGroups(x.data, x.shape, groups, op, output.dtype, totals, 0, 0, x.data.length);
                    output.data.set(totals);
                    return output.data;
                }
                const job = { op, "x": { "data": x.data, "shape": x.shape }, axes, "dtype": output.dtype, split, "count": groups.count, "output": output.data };
                return runJob(device, "reduce", job, output.data);
            }
        })
    });
}

reductionKernel("reduceSum", "sum");
reductionKernel("reduceMean", "mean");
reductionKernel("reduceMax", "max");
