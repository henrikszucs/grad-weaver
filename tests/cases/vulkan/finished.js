// Vulkan cases: products finished by the element-wise work after them (src/core/compiler/
// epilogues.js, src/backend/vulkan/kernels/finished-products.js): a matmul or matmulTransposed of
// bfloat16 on the matrix units whose result only a fused group reads, that group's work done as the
// product's results are stored. A dense layer's bias and GELU in float32 rounded to bfloat16, a
// residual added and its float32 and bfloat16 written, inputs of the result's shape in bfloat16 and
// float32 (read 8 at a time), a bias, a row's value and a scalar (one at a time); rows of a multiple
// of 8 values (written 8 at a time) and not (one by one); batched products, a transposed operand;
// and those the plan runs apart: a product whose sum is split, one whose result is also fetched, one
// whose work writes a byte (as the interpreter, its plan's kernels said). Skipped where the device
// has no matrices of bfloat16. Run in Node by tests/vulkan/vulkan-finished.test.js, and on "cuda"
// by tests/cuda/cuda-finished.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { caseList, check, compare, gpuBackend, newGraph, skipCase } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// Values from a seed: multiples of 1/8 in [-2, 2], exact in bfloat16, whose products' sums are
// exact in float32: the product's result is the interpreter's, the work after it within float32's.
const values = (count, seed) => Array.from({ "length": count }, (_, k) => (((k * 7 + seed * 13) % 33) - 16) / 8);
const sizeOf = (shape) => shape.reduce((a, b) => a * b, 1);

const withMatrices = (run) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => {
    const { device } = getResource(resource);
    if (!device.target.bfloat16Matrix) {
        skipCase(`${device.name} has no cooperative matrices of bfloat16 (bfloat16Matrix)`);
    }
    return run(device);
});

// The kernels of a step's plan on `device`, by op of their units ("fused(matmul, ...)" and the like).
function kernelsOf(device, graph, step) {
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device });
    try {
        return executable.plan().nodes.map((node) => `${node.op}: ${node.kernel}`);
    } finally {
        executable.dispose();
    }
}

// Checks that `count` units of the plan are a product finished by work after it.
function finishedIn(kernels, count, label) {
    const finished = kernels.filter((line) => line.endsWith(".finished"));
    check(finished.length === count, `${label}: ${finished.length} finished products, not ${count}: ${kernels.join("; ")}`);
}

// GPT-2's work after a product: bias, GELU (tanh's), the float32 before it and bfloat16 after.
function dense(ops, x, kernel, bias) {
    const h = ops.add(ops.cast(ops.matmul(x, kernel), "float32"), bias);
    const inner = ops.mul(ops.add(h, ops.mul(ops.mul(ops.mul(h, h), h), 0.044715)), Math.sqrt(2 / Math.PI));
    return [h, ops.cast(ops.mul(ops.mul(h, 0.5), ops.add(ops.tanh(inner), 1)), "bfloat16")];
}

add("a product finished by its bias and GELU, and one by a residual, a row's value and a scalar, agree with the interpreter: rows of 8 values and not, batched", () => withMatrices(async (device) => {
    const { graph, ops } = newGraph();
    const feeds = {};
    const input = (name, shape, dtype, seed) => {
        feeds[name] = [values(sizeOf(shape), seed), shape, dtype];
        return ops.input(name, shape, dtype);
    };
    const fetches = [];
    // [x, kernel]: rows of 136 and 130 values, a batch of x over one kernel.
    for (const [k, [xShape, kernelShape]] of [[[100, 40], [40, 136]], [[100, 41], [41, 130]], [[3, 70, 24], [24, 40]]].entries()) {
        const units = kernelShape[1];
        fetches.push(...dense(ops, input(`x${k}`, xShape, "bfloat16", k), input(`w${k}`, kernelShape, "bfloat16", k + 3), input(`b${k}`, [units], "float32", k + 5)));
    }
    // A batched product, B not shared, finished by a residual of bfloat16 (whole), a value a row and a scalar.
    const product = ops.cast(ops.matmul(input("p", [2, 70, 24], "bfloat16", 7), input("q", [2, 24, 40], "bfloat16", 8)), "float32");
    const residual = ops.cast(input("r", [2, 70, 40], "bfloat16", 9), "float32");
    const sum = ops.add(ops.mul(ops.add(product, residual), input("row", [2, 70, 1], "float32", 10)), 0.25);
    fetches.push(sum, ops.cast(sum, "bfloat16"));
    const step = { fetches };
    finishedIn(kernelsOf(device, graph, step), 4, "plan");
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12 });
}));

add("matmulTransposed finished by the work after it (a gradient's GELU, float32 read whole), agrees with the interpreter", () => withMatrices(async (device) => {
    const { graph, ops } = newGraph();
    const feeds = {};
    const input = (name, shape, dtype, seed) => {
        feeds[name] = [values(sizeOf(shape), seed), shape, dtype];
        return ops.input(name, shape, dtype);
    };
    // [a, b, axesA, axesB]: B transposed, and A transposed.
    const fetches = [[[100, 40], [136, 40], null, [1, 0]], [[40, 104], [40, 136], [1, 0], null]].flatMap(([a, b, axesA, axesB], k) => {
        const product = ops.cast(ops.matmulTransposed(input(`a${k}`, a, "bfloat16", k), input(`b${k}`, b, "bfloat16", k + 2), axesA, axesB), "float32");
        const h = input(`h${k}`, [a[axesA ? 1 : 0], b[axesB ? 0 : 1]], "float32", k + 4);
        const gradient = ops.mul(product, ops.add(ops.tanh(ops.mul(h, 0.5)), 1));
        return [gradient, ops.cast(gradient, "bfloat16")];
    });
    const step = { fetches };
    finishedIn(kernelsOf(device, graph, step), 2, "plan");
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12 });
}));

add("products the plan runs apart from the work after them (a split sum, a result fetched too, a byte written) agree with the interpreter", () => withMatrices(async (device) => {
    const { graph, ops } = newGraph();
    const feeds = {};
    const input = (name, shape, dtype, seed) => {
        feeds[name] = [values(sizeOf(shape), seed), shape, dtype];
        return ops.input(name, shape, dtype);
    };
    // Few tiles and a long sum: split, its chunks added up by a second pass.
    const split = dense(ops, input("x0", [64, 1000], "bfloat16", 1), input("w0", [1000, 136], "bfloat16", 2), input("b0", [136], "float32", 3));
    // A result fetched too.
    const fetched = ops.matmul(input("x1", [100, 40], "bfloat16", 4), input("w1", [40, 136], "bfloat16", 5));
    // A result compared: bool, a byte a value.
    const compared = ops.greater(ops.cast(ops.matmul(input("x2", [100, 40], "bfloat16", 6), input("w2", [40, 136], "bfloat16", 7)), "float32"), 0.5);
    const step = { "fetches": [...split, fetched, ops.add(ops.cast(fetched, "float32"), 1), compared] };
    const kernels = kernelsOf(device, graph, step);
    finishedIn(kernels, 0, "plan");
    check(kernels.filter((line) => line.startsWith("matmul:")).length === 3, `the products apart: ${kernels.join("; ")}`);
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12 });
}));
