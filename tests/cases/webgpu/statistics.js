// GPU cases: a value's mean and variance over the same axes as one kernel (src/core/compiler/
// statistics.js, src/backend/webgpu/shaders/statistics.js): a batch normalization's, of float32
// and of the bfloat16 that reduceWidened reads, of columns and of rows, as the interpreter, its
// plan's kernels said. On "vulkan" and "cuda" one pass (the fence of the device's scope:
// momentsOnePass()), on "webgpu" two or three (the moments, their chunks merged, the mean and the
// variance). Run on "webgpu" in Node by tests/gpu/webgpu-statistics.test.js and in a browser, on
// "vulkan" by tests/vulkan/vulkan-statistics.test.js, and on "cuda" by
// tests/cuda/cuda-statistics.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { caseList, check, compare, gpuBackend, newGraph } from "./checks.js";
import { onResource } from "./tensors.js";

export const { cases, add } = caseList();

const values = (count, seed) => Array.from({ "length": count }, (_, k) => (((k * 7 + seed * 13) % 33) - 16) / 8);
const onDevice = (run) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => run(getResource(resource).device));

// The kernels of a step's plan at a batch size, a line per unit, small work on the device too.
function kernelsOf(device, graph, step, batch) {
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device, "smallOnHost": false });
    try {
        return executable.plan(batch).nodes.map((node) => `${node.op}: ${node.kernel}`);
    } finally {
        executable.dispose();
    }
}

add("a value's mean and variance over the same axes are one kernel, of float32 and of bfloat16, of columns and of rows, as the interpreter", () => onDevice(async (device) => {
    const { graph, ops } = newGraph();
    const columns = ops.input("columns", [BATCH, 8, 8, 64]);
    const narrow = ops.cast(ops.input("narrow", [BATCH, 8, 8, 64], "bfloat16"), "float32");
    const rows = ops.input("rows", [4, 6000]);
    const fetches = [
        ops.reduceMean(columns, [0, 1, 2]), ops.variance(columns, [0, 1, 2]),
        ops.variance(narrow, [0, 1, 2]), ops.reduceMean(narrow, [0, 1, 2]),
        ops.reduceMean(rows, [1], true), ops.variance(rows, [1], true)
    ];
    const batch = 16;
    const kernels = kernelsOf(device, graph, { fetches }, batch);
    check(kernels.filter((line) => line.endsWith(".statistics.moments")).length === 3, `three of one kernel each: ${kernels.join("; ")}`);
    const feeds = {
        "columns": [values(batch * 4096, 1).map((value) => value + 1000), [batch, 8, 8, 64]],
        "narrow": [values(batch * 4096, 2), [batch, 8, 8, 64], "bfloat16"],
        "rows": [values(24000, 3), [4, 6000]]
    };
    // Values near 1,000 keep the variance's accuracy (Welford's moments, not squares less a square).
    await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12, "smallOnHost": false });
}));
