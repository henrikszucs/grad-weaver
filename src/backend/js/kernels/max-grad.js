// The "js" kernel of reduceMaxGrad (the gradient of reduceMax), with its decomposition's arithmetic
// (see composite.js): in each group of x, an element that no other is larger than is one of the
// largest (1, else 0); the gradient of the group times that, rounded, divided by how many there
// are, rounded. The counts are whole numbers, exact in any order.

import "../../../ops/definitions/index.js";
import { normalizeAxes } from "../../../core/graph/shape.js";
import { offsetMap, stridesOf } from "../../../ops/reference/util.js";
import { compositeKernel } from "./composite.js";

compositeKernel("reduceMaxGrad", "js.reduceMaxGrad.groups", ([x, y, g], output, { axes }, round) => {
    const reduced = new Set(normalizeAxes(axes, x.shape.length));
    const strides = stridesOf(x.shape);
    const keptAxes = x.shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    // Where each group starts in x, and where each of its elements is from there.
    const starts = offsetMap(keptAxes.map((axis) => x.shape[axis]), keptAxes.map((axis) => strides[axis]));
    const offsets = offsetMap(reducedAxes.map((axis) => x.shape[axis]), reducedAxes.map((axis) => strides[axis]));
    const result = output.data;
    for (let group = 0; group < starts.length; group++) {
        const largest = y.data[group];
        let ties = 0;
        for (const offset of offsets) {
            ties += largest > x.data[starts[group] + offset] ? 0 : 1;
        }
        ties = round(ties);
        for (const offset of offsets) {
            const at = starts[group] + offset;
            result[at] = round(round(g.data[group] * (largest > x.data[at] ? 0 : 1)) / ties);
        }
    }
    return result;
});
