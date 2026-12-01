// "wasm" kernels of the reductions reduceSum, reduceMean and reduceMax, and of reduceMaxGrad (the
// gradient of reduceMax: max pooling's), in WebAssembly SIMD (reduce-text.js), for float32 and
// float64, bit for bit the "js" kernels' (backend/js/kernels/reduce.js, max-grad.js). They take
// the forms of x that the layers make (windowsOf()): channels last, which are the lanes, with up
// to two kept and two reduced blocks of axes before them (pooling windows, the bias gradient of a
// Dense or convolution layer, global pooling), or a reduction of the last axes (a row of x for
// each group, one channel). Other forms and dtypes run on the "js" kernels.
//
// Each kernel is a job (backend/js/threads/jobs.js) whose units are an outer index's chunks of
// channels (as many as a block of the widest width holds), which the device's threads share: a
// group's elements are combined by one thread, in order.

import { normalizeAxes } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { defineJob } from "../../js/threads/jobs.js";
import { runJob } from "../../js/threads/run.js";
import { registerKernel } from "../../kernels.js";
import { compileModule } from "../assembler/index.js";
import { exportsOf } from "../threads.js";
import { rangesOf } from "./block-text.js";
import { reduceModuleText, widthsOf } from "./reduce-text.js";

const DTYPES = ["float32", "float64"];
const SIZES = { "float32": 4, "float64": 8 };

// The work of each element of x, in what a multiply-add of the products costs, for the choice
// between one thread and several.
const WORK = { "reduceSum": 2, "reduceMean": 2, "reduceMax": 2, "reduceMaxGrad": 6 };

/**
 * x of `shape` reduced over `axes`, as groups by elements: { lanes, k1, k2, r1, r2, outer, count },
 * or null where it has more than two kept or two reduced blocks of axes before its channels. Axes
 * of size 1 do not count, and neighbouring axes that are both kept or both reduced are one block,
 * { size, stride } (in elements). The channels (`lanes`) are the last block where it is kept, and
 * 1 otherwise; k1 and k2 are the kept blocks before them, r1 and r2 the reduced ones, in their
 * order in x (a missing one has size 1); `outer` is k1's size times k2's, `count` the elements of
 * a group.
 */
export function windowsOf(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const blocks = [];
    shape.forEach((size, axis) => {
        if (size === 1) {
            return;
        }
        if (blocks.length > 0 && blocks.at(-1).reduced === reduced.has(axis)) {
            blocks.at(-1).size *= size;
        } else {
            blocks.push({ "reduced": reduced.has(axis), size });
        }
    });
    let stride = 1;
    for (let index = blocks.length - 1; index >= 0; index--) {
        blocks[index].stride = stride;
        stride *= blocks[index].size;
    }
    const lanes = blocks.length > 0 && !blocks.at(-1).reduced ? blocks.pop().size : 1;
    const kept = blocks.filter((block) => !block.reduced);
    const summed = blocks.filter((block) => block.reduced);
    if (kept.length > 2 || summed.length > 2) {
        return null;
    }
    const two = (list) => [0, 1].map((index) => ({ "size": list[index]?.size ?? 1, "stride": list[index]?.stride ?? 0 }));
    const [k1, k2] = two(kept);
    const [r1, r2] = two(summed);
    return { lanes, k1, k2, r1, r2, "outer": k1.size * k2.size, "count": r1.size * r2.size };
}

// True if the kernels take a node: float32 or float64 throughout, x in a form windowsOf() takes.
// While a step compiles, the batch dimension is not a number yet; then only the dtypes are looked
// at, and the form when the kernel is chosen for a batch size (the "js" kernels take every form).
function supports(node) {
    const { dtype } = node.output;
    if (!DTYPES.includes(dtype) || !node.inputs.every((input) => input.dtype === dtype)) {
        return false;
    }
    const x = node.inputs[0].shape;
    return !x.every((dimension) => typeof dimension === "number") || windowsOf(x, node.attrs.axes) !== null;
}

/**
 * A reduction job: { key, widths, chunks, lanes, outer, args }: the module's block widths, the
 * chunks of channels of an outer index (of the widest width), and the functions' arguments after
 * the range (see PARAMS in reduce-text.js, and the count). Its units are the outer indices'
 * chunks, one outer index after another.
 */
defineJob("wasm.reduce", {
    "units": (job) => job.outer * job.chunks,
    "work": (job) => job.work,
    "run": (job, start, end) => {
        const exports = exportsOf(job.key);
        // Outer indices [first, last), channels [from, to): each block width's range.
        const blocks = (first, last, from, to) => {
            for (const [width, blockStart, blockEnd] of rangesOf(to - from, job.widths)) {
                exports[`block${width}`](first, last, from + blockStart, from + blockEnd, ...job.args);
            }
        };
        const [widest] = job.widths;
        for (let unit = start; unit < end;) {
            const outer = Math.floor(unit / job.chunks);
            const chunk = unit - outer * job.chunks;
            if (chunk === 0 && end - unit >= job.chunks) {
                // Whole outer indices.
                const count = Math.floor((end - unit) / job.chunks);
                blocks(outer, outer + count, 0, job.lanes);
                unit += count * job.chunks;
            } else {
                const last = Math.min(job.chunks, chunk + end - unit);
                blocks(outer, outer + 1, chunk * widest, Math.min(job.lanes, last * widest));
                unit += last - chunk;
            }
        }
    }
});

function create(node, device) {
    const { op } = node;
    const { dtype } = node.output;
    const size = SIZES[dtype];
    const x = node.inputs[0].shape;
    const { lanes, k1, k2, r1, r2, outer, count } = windowsOf(x, node.attrs.axes);
    const widths = widthsOf(op, dtype);
    const key = device.instanceKey(compileModule(reduceModuleText({ op, dtype, "shared": device.shared })));
    const job = {
        key, widths, lanes, outer, "chunks": Math.ceil(lanes / widths[0]),
        // x, out, y, g (filled in when it runs), then the sizes and strides.
        "args": [0, 0, 0, 0, k2.size, k1.stride * size, k2.stride * size, r1.size, r1.stride * size, r2.size, r2.stride * size, lanes, count],
        "work": WORK[op] * outer * lanes * count
    };
    return {
        "run": (inputs, output) => {
            const [xData, y, g] = inputs.map((input) => input.data);
            job.args[0] = xData.byteOffset;
            job.args[1] = output.data.byteOffset;
            job.args[2] = y?.byteOffset ?? 0;
            job.args[3] = g?.byteOffset ?? 0;
            return runJob(device, "wasm.reduce", job, output.data);
        }
    };
}

for (const op of ["reduceSum", "reduceMean", "reduceMax", "reduceMaxGrad"]) {
    registerKernel({
        op, "backend": "wasm", "name": `wasm.${op}.simd`, "dtypes": DTYPES, supports,
        // Cheaper than the "js" kernels (0.25).
        "cost": () => 0.1,
        create
    });
}
