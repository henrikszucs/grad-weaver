// What resample.mjs times, in Node and in a browser (resample-page.mjs): an image resized to half
// its size and to double with each filter (resize: a resample along each spatial axis in turn, or
// for nearest doubling a repeat), with and without antialiasing, alone and with its gradient (the
// transposed resample). The image is a variable kept on the device, of random values; only a sum
// is read back, and the time of a step that sums a variable of the result's shape is taken off.
// Free of Node, for the page.

import { gradients } from "../../../src/core/compiler/autodiff.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { storeFor } from "../../../src/model/replica.js";

export const FILTERS = ["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"];
export const COLUMNS = ["half", "half, no aa", "double", "half + grad", "double + grad"];

// Nearest and area ignore antialiasing: their "half, no aa" would be "half" again.
const WITHOUT_ANTIALIAS = new Set(["linear", "cubic", "lanczos3", "lanczos5"]);

/**
 * The value a column computes for one filter, from variables made by `v(name, shape)`, or null
 * where the column is another's. `size` is the image's height and width.
 */
export function caseOf(filter, column, { size, channels, batch }) {
    const shape = [batch, size, size, channels];
    const half = Math.max(1, Math.floor(size / 2));
    const to = column.startsWith("double") ? [size * 2, size * 2] : [half, half];
    const antialias = column !== "half, no aa";
    if (!antialias && !WITHOUT_ANTIALIAS.has(filter)) {
        return null;
    }
    if (!column.endsWith("+ grad")) {
        return (ops, v) => ops.resize(v("x", shape), to, filter, antialias);
    }
    // The gradient with respect to x of the sum of the result times a variable of its shape.
    return (ops, v, graph) => {
        const x = v("x", shape);
        const resized = ops.resize(x, to, filter, antialias);
        return gradients(graph, ops, ops.reduceSum(ops.mul(resized, v("g", resized.shape))), [x])[0];
    };
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];

// The median milliseconds of a step that sums what `build` computes, and the shape of what it sums.
async function timeStep(backend, device, build, runs) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const shapes = new Map();
    const variable = (name, shape) => {
        shapes.set(name, shape);
        return ops.read(graph.addVariable(name, shape));
    };
    const value = build(ops, variable, graph);
    const step = { "fetches": [ops.reduceSum(value)] };
    const store = storeFor(graph, device);
    const random = new Random(9, "resample");
    for (const [name, shape] of shapes) {
        await store.set(name, Float32Array.from({ "length": shape.reduce((a, b) => a * b) }, () => random.normal()));
    }
    const executable = new Executable(graph, step, { backend, device });
    try {
        const times = [];
        for (let index = 0; index < runs + 2; index++) {
            const start = performance.now();
            (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
            times.push(performance.now() - start);
        }
        // The first two runs prepare the plan, compile and warm the code up.
        return { "ms": median(times.slice(2)), "shape": value.shape };
    } finally {
        executable.dispose();
        store.dispose?.();
    }
}

// The milliseconds of each column for one filter on a device (null for a column that is another's).
export async function timeFilter(backend, device, filter, { runs, ...image }) {
    const columns = [];
    for (const column of COLUMNS) {
        const build = caseOf(filter, column, image);
        if (build === null) {
            columns.push(null);
            continue;
        }
        const timed = await timeStep(backend, device, build, runs);
        const overhead = await timeStep(backend, device, (ops, v) => v("y", timed.shape), runs);
        columns.push(timed.ms - overhead.ms);
    }
    return columns;
}
