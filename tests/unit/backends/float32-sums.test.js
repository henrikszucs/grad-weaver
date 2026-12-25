// Products whose float sums are added up in float32 (their `accumulate` "float32", the compile
// option of decision 1 of the inference-speed plan) on the CPU backends: "js" rounds each product
// and addition as the reference does, "wasm" sums four columns to a SIMD value in float32 (blocks
// of 16 columns), and both agree with the interpreter bit for bit, on any number of threads, for
// matmul, its transposes read in place (matmulTransposed), dense with relu, batches of products, and
// conv2d and conv2dBias, of one group ("wasm") or several (the "js" kernel, on "wasm" too).
// A model's compile option: tests/unit/model/float32-sums.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import js from "../../../src/backend/js/index.js";
import { splitEveryJob } from "../../../src/backend/cpu/threads/run.js";
import wasm from "../../../src/backend/wasm/index.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, newGraph, sizeOf } from "../../helpers/helpers.js";

const random = new Random(51, "float32-sums");
// Values of very different sizes, whose float32 sums differ from those in doubles.
const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 10 ** random.below(5));

// Runs `fetches` with the interpreter and compiled on `device`, and checks them bit for bit;
// returns the plan's kernels.
function agree(graph, fetches, feeds, backend, device) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, shape]) => [name, new Tensor(numbers(sizeOf(shape)), shape)]));
    const expected = run(graph, { "feeds": tensors, fetches });
    const executable = new Executable(graph, { fetches }, { backend, device });
    const actual = executable.run({ "feeds": tensors });
    actual.forEach((tensor, index) => assertSameValues(tensor[VALUES], expected[index][VALUES], `${backend}: fetch ${index}`));
    const kernels = executable.plan().nodes.map((node) => node.kernel);
    const values = expected.map((tensor) => Array.from(tensor[VALUES]));
    [...actual, ...expected, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return { kernels, "expected": values };
}

for (const [name, module] of [["js", js], ["wasm", wasm]]) {
    for (const threads of [1, 3]) {
        test(`${name} on ${threads} thread(s): products with float32 sums are the interpreter's, bit for bit`, async () => {
            const device = await module.createDevice({ "resource": `float32-sums-${name}-${threads}`, "options": { threads } });
            if (device.pool) {
                splitEveryJob(device.pool);
            }
            try {
                // Rows of whole blocks of 4 and some left over; columns of blocks of 16, 8, 2 and 1.
                for (const [rows, columns] of [[1, 1], [3, 19], [9, 37], [4, 16]]) {
                    const { graph, ops } = newGraph();
                    const x = ops.input("x", [rows, 300]);
                    const w = ops.input("w", [300, columns]);
                    const wt = ops.input("wt", [columns, 300]);
                    const xt = ops.input("xt", [300, rows]);
                    const bias = ops.input("bias", [columns]);
                    const fetches = [
                        ops.matmul(x, w, "float32"),
                        ops.matmul(x, ops.transpose(wt), "float32"),
                        ops.matmul(ops.transpose(xt), w, "float32"),
                        ops.dense(x, w, bias, "relu", "float32"),
                        ops.matmul(x, w)
                    ];
                    const { kernels, expected } = agree(graph, fetches, { "x": [rows, 300], "w": [300, columns], "wt": [columns, 300], "xt": [300, rows], "bias": [columns] }, name, device);
                    assert.ok(kernels.some((kernel) => kernel.endsWith(".matmulTransposed.rows") || kernel.endsWith(".matmulTransposed.simd")), `the transposes read in place: ${kernels.join(", ")}`);
                    if (rows * columns > 4) {
                        assert.ok(expected[0].some((value, index) => !Object.is(value, expected[4][index])), "float32 sums differ from those in doubles here");
                    }
                }
                // A batch of products.
                const { graph, ops } = newGraph();
                agree(graph, [ops.matmul(ops.input("p", [3, 5, 40]), ops.input("q", [3, 40, 21]), "float32")], { "p": [3, 5, 40], "q": [3, 40, 21] }, name, device);
                // Convolutions: padding, strides and dilations, conv2dBias with relu, two groups.
                const conv = newGraph();
                const image = conv.ops.input("image", [3, 9, 11, 6]);
                const kernel = conv.ops.input("kernel", [3, 3, 6, 13]);
                const halves = conv.ops.input("halves", [3, 3, 3, 8]);
                const offsets = conv.ops.input("offsets", [13]);
                const convolved = agree(conv.graph, [
                    conv.ops.conv2d(image, kernel, [1, 1], "same", [1, 1], 1, null, "float32"),
                    conv.ops.conv2d(image, kernel, [2, 1], "valid", [1, 2], 1, null, "float32"),
                    conv.ops.conv2dBias(image, kernel, offsets, [1, 1], "same", "relu", [1, 1], 1, null, "float32"),
                    conv.ops.conv2d(image, halves, [1, 1], "same", [1, 1], 2, null, "float32"),
                    conv.ops.conv2d(image, kernel, [1, 1], "same")
                ], { "image": [3, 9, 11, 6], "kernel": [3, 3, 6, 13], "halves": [3, 3, 3, 8], "offsets": [13] }, name, device);
                assert.ok(convolved.expected[0].some((value, index) => !Object.is(value, convolved.expected[4][index])), "float32 sums differ from those in doubles here");
            } finally {
                device.destroy();
            }
        });
    }
}

for (const [name, module] of [["js", js], ["wasm", wasm]]) {
    test(`${name}: a wide packed float, held in doubles, and narrow integers sum under accumulate float32 as the interpreter does`, async () => {
        // "wasm" took a float32_e9m22 node as float64 and summed in doubles; int16 sums were rounded.
        const device = await module.createDevice({ "resource": `float32-sums-wide-${name}`, "options": { "threads": 1 } });
        try {
            for (const dtype of ["float32_e9m22", "float24_e9m14", "int16", "uint8"]) {
                const { graph, ops } = newGraph();
                const a = ops.input("a", [3, 5], dtype);
                const b = ops.input("b", [5, 4], dtype);
                const image = ops.input("image", [2, 5, 5, 3], dtype);
                const kernel = ops.input("kernel", [3, 3, 3, 4], dtype);
                const fetches = [ops.matmul(a, b, "float32"), ops.conv2d(image, kernel, [1, 1], "same", [1, 1], 1, null, "float32")];
                const feeds = Object.fromEntries([["a", [3, 5]], ["b", [5, 4]], ["image", [2, 5, 5, 3]], ["kernel", [3, 3, 3, 4]]]
                    .map(([input, shape]) => [input, new Tensor(numbers(sizeOf(shape)).map((value) => (dtype.startsWith("float") ? value : Math.round(value) % 120)), shape, { dtype })]));
                const expected = run(graph, { feeds, fetches });
                const executable = new Executable(graph, { fetches }, { "backend": name, device });
                const actual = executable.run({ feeds });
                actual.forEach((tensor, index) => assertSameValues(tensor[VALUES], expected[index][VALUES], `${name} ${dtype}: fetch ${index}`));
                [...actual, ...expected, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
                executable.dispose();
            }
        } finally {
            device.destroy();
        }
    });
}
