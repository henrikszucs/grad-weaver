// The "js" kernel of reduceMaxGrad (the gradient of reduceMax), with its decomposition's arithmetic
// (see composite.js): in each group of x, an element that no other is larger than is one of the
// largest (1, else 0); the gradient of the group times that, rounded, divided by how many there
// are, rounded. The counts are whole numbers, exact in any order. x is walked a row at a time
// (groups.js): once to count each group's largest elements, once to share out its gradient.

import "../../../ops/definitions/index.js";
import { compositeKernel } from "./composite.js";
import { forEachRow, groupsOf } from "./groups.js";

compositeKernel("reduceMaxGrad", "js.reduceMaxGrad.groups", ([x, y, g], output, { axes }, round) => {
    const groups = groupsOf(x.shape, axes);
    const { at, step } = groups.index;
    const values = x.data;
    const largest = y.data;
    const counts = new Float64Array(groups.count);
    forEachRow(x.shape, (start, end) => {
        for (let i = start, group = at(start); i < end; i++, group += step) {
            counts[group] += largest[group] > values[i] ? 0 : 1;
        }
    });
    for (let group = 0; group < groups.count; group++) {
        counts[group] = round(counts[group]);
    }
    const result = output.data;
    forEachRow(x.shape, (start, end) => {
        for (let i = start, group = at(start); i < end; i++, group += step) {
            result[i] = round(round(g.data[group] * (largest[group] > values[i] ? 0 : 1)) / counts[group]);
        }
    });
    return result;
});
