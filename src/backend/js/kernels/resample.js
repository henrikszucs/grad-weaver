// The "js" kernel of resample, with the reference's arithmetic (ops/reference/resample.js): each
// result element sums its taps in doubles from +0, in the table's order, and is rounded once as it
// is stored; nearest copies. It walks a row of the result at a time (one position along the axis,
// the elements after it), each element summing its taps on its own; the rows are a job
// (cpu/threads/jobs.js), which the device's threads share when it has several. The results are bit
// for bit the reference's.

import "../../../ops/definitions/index.js";
import { methodOf, tapsOfNode } from "../../../ops/definitions/resample-taps.js";
import { around, wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";
import { generalDTypes } from "./dtypes.js";
import { defineJob } from "../../cpu/threads/jobs.js";
import { runJob } from "../../cpu/threads/run.js";

// Result rows [start, end) of a resample: { x, length, inner, count, taps, indices, weights, mode,
// output }, mode "copy" (nearest), "sum" (its transpose; "wrap" for 32-bit integers) or "weigh".
// Each element is summed on its own, its taps in order: the elements of a row read the same taps'
// rows of the input, element by element.
function resampleRows(job, start, end) {
    const { x, length, inner, count, taps, indices, weights, mode, output } = job;
    // Where each tap's row of the input starts, for the row at hand.
    const firsts = new Int32Array(taps);
    for (let row = start; row < end; row++) {
        const r = row % count;
        const source = (row - r) / count * length * inner;
        const at = row * inner;
        if (mode === "copy") {
            const first = source + indices[r * taps] * inner;
            for (let k = 0; k < inner; k++) {
                output[at + k] = x[first + k];
            }
            continue;
        }
        let used = 0;
        while (used < taps && indices[r * taps + used] >= 0) {
            firsts[used] = source + indices[r * taps + used] * inner;
            used++;
        }
        if (mode === "weigh") {
            const from = r * taps;
            for (let k = 0; k < inner; k++) {
                let sum = 0;
                for (let t = 0; t < used; t++) {
                    sum += weights[from + t] * x[firsts[t] + k];
                }
                output[at + k] = sum;
            }
        } else if (mode === "wrap") {
            for (let k = 0; k < inner; k++) {
                let sum = 0;
                for (let t = 0; t < used; t++) {
                    sum = (sum + x[firsts[t] + k]) | 0;
                }
                output[at + k] = sum;
            }
        } else {
            for (let k = 0; k < inner; k++) {
                let sum = 0;
                for (let t = 0; t < used; t++) {
                    sum += x[firsts[t] + k];
                }
                output[at + k] = sum;
            }
        }
    }
}

defineJob("resample", {
    "units": (job) => job.rows,
    "work": (job) => job.rows * job.inner * job.taps,
    "run": (job, start, end) => resampleRows(job, start, end)
});

registerKernel({
    "op": "resample",
    "backend": "js",
    "name": "js.resample.rows",
    "dtypes": generalDTypes,
    "cost": () => 0.25,
    "create": (node, device) => {
        const [x] = node.inputs;
        const [outer, length, inner] = around(x.shape, node.attrs.axis);
        const { count, taps, indices, weights } = tapsOfNode(x.shape, node.attrs, node.output.dtype);
        const nearest = methodOf(node.attrs.method) === "nearest";
        const mode = !nearest ? "weigh" : (!node.attrs.transposed ? "copy" : (wrapsAt32Bits(node.output.dtype) ? "wrap" : "sum"));
        return {
            "run": ([input], output) => {
                const job = { "x": input.data, length, inner, count, taps, indices, weights, mode, "rows": outer * count, "output": output.data };
                return runJob(device, "resample", job, output.data);
            }
        };
    }
});
