// Vulkan cases: reductions that read through the element-wise work before them (src/core/compiler/
// prologues.js, src/backend/vulkan/kernels/reduction-prologues.js): sums and means of float32
// that the split reduction's kernel works out as it loads, from the work's inputs at each
// element's place. A batch normalization's gradient as its parts (two sums of columns of a mask,
// the gradient and x of bfloat16, and the work after them, one kernel), a mean over the last axis
// of few rows (split rows), and a sum the plan runs apart at its size (too small to split): each as
// the interpreter, its plan's kernels said. Run in Node by tests/vulkan/vulkan-fused-reductions.test.js,
// and on "cuda" by tests/cuda/cuda-fused-reductions.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { caseList, check, compare, gpuBackend, newGraph } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const values = (count, seed) => Array.from({ "length": count }, (_, k) => (((k * 7 + seed * 13) % 33) - 16) / 8);
const sizeOf = (shape) => shape.reduce((a, b) => a * b, 1);
const onDevice = (run) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => run(getResource(resource).device));

// The kernels of a step's plan at a batch size, a line per unit.
function kernelsOf(device, graph, step, batch) {
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device });
    try {
        return executable.plan(batch).nodes.map((node) => `${node.op}: ${node.kernel}`);
    } finally {
        executable.dispose();
    }
}

// A batch normalization's gradient over channels last, as its parts, with x̂ worked out again.
function normalizationGradient(ops, graph, [height, width, channels]) {
    const shape = [BATCH, height, width, channels];
    const mask = ops.input("mask", shape, "bool");
    const dy = ops.select(mask, ops.cast(ops.input("dy", shape, "bfloat16"), "float32"), 0);
    const [x, mean, deviation] = [ops.input("x", shape, "bfloat16"), ops.input("mean", [channels]), ops.input("deviation", [channels])];
    const normalized = () => ops.div(ops.sub(ops.cast(x, "float32"), mean), deviation);
    graph.recomputing = true;
    const centered = normalized();
    graph.recomputing = false;
    const count = height * width;
    const sumDy = ops.reduceSum(dy, [0, 1, 2], true);
    const sumDyX = ops.reduceSum(ops.mul(dy, centered), [0, 1, 2], true);
    graph.recomputing = true;
    const again = normalized();
    graph.recomputing = false;
    const dx = ops.cast(ops.sub(ops.sub(dy, ops.div(sumDy, count)), ops.mul(again, ops.div(sumDyX, count))), "bfloat16");
    return [dx, ops.reshape(sumDy, [channels]), ops.reshape(sumDyX, [channels])];
}

add("a batch normalization's gradient reads the mask, the gradient and x through its sums, and works the rest out in one kernel, as the interpreter", () => onDevice(async (device) => {
    const { graph, ops } = newGraph();
    const sizes = [32, 32, 24];
    const fetches = normalizationGradient(ops, graph, sizes);
    const batch = 8;
    const shape = [batch, ...sizes];
    const mask = values(sizeOf(shape), 1).map((value) => (value > -1 ? 1 : 0));
    const feeds = {
        mask: [mask, shape, "bool"],
        "dy": [values(sizeOf(shape), 2), shape, "bfloat16"],
        "x": [values(sizeOf(shape), 3), shape, "bfloat16"],
        "mean": [values(24, 4).map((value) => value / 4), [24]],
        "deviation": [values(24, 5).map((value) => Math.abs(value) + 0.5), [24]]
    };
    const kernels = kernelsOf(device, graph, { fetches }, batch);
    check(kernels.filter((line) => line.endsWith(".reduceSum.ofFused")).length === 2, `two sums of work: ${kernels.join("; ")}`);
    check(kernels.filter((line) => line.endsWith(".generated") && line.includes("select")).length === 1, `one kernel after them: ${kernels.join("; ")}`);
    // Sums of float32 in another order: within a few roundings of their size.
    await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12 });
}));

add("a mean over the last axis of few long rows reads through its work; a sum too small to split runs apart; both as the interpreter", () => onDevice(async (device) => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [4, 20000]);
    const b = ops.input("b", [20000]);
    const mean = ops.reduceMean(ops.mul(ops.tanh(a), b), [1]);
    const small = ops.input("small", [6, 5]);
    const sum = ops.reduceSum(ops.mul(ops.exp(small), 0.5), [0]);
    const fetches = [mean, sum];
    const kernels = kernelsOf(device, graph, { fetches });
    check(kernels.some((line) => line.endsWith(".reduceMean.ofFused")), `the mean of work: ${kernels.join("; ")}`);
    check(kernels.some((line) => line.startsWith("reduceSum:")), `the small sum apart: ${kernels.join("; ")}`);
    const feeds = { "a": [values(80000, 6).map((value) => value / 2), [4, 20000]], "b": [values(20000, 7), [20000]], "small": [values(30, 8), [6, 5]] };
    await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12 });
}));
