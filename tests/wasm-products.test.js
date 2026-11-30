// The "wasm" backend's matrix products in WebAssembly SIMD (src/backend/wasm/kernels/products.js):
// bit for bit the interpreter's results for every form they take (matrices, a matrix applied to
// the last axis, batches, transposes read in place, dense with and without relu), in float32 and
// float64, with NaN, infinities and -0, on shapes with whole blocks and leftovers; and the "js"
// kernels for everything else.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import wasm from "../src/backend/wasm/index.js";
import { BATCH } from "../src/core/graph/batch.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { MemoryVariableStore, VariableStore } from "../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { assertSameValues, newGraph } from "./helpers.js";

const device = await wasm.createDevice({ "resource": "wasm-products" });
const random = new Random(5, "wasm-products");

// Values with every kind of special number among them.
function numbers(count) {
    const values = Array.from({ "length": count }, () => random.normal());
    [NaN, Infinity, -Infinity, -0, 3e38, -1e-40].forEach((value, index) => {
        if (index < count / 8) {
            values[random.below(count)] = value;
        }
    });
    return values;
}

// Runs fetches with the interpreter and on the device, compares every result bit for bit, and
// returns the kernel of each unit of the plan.
function compare(graph, fetches, feeds, { variables = null } = {}) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const executable = new Executable(graph, { fetches }, { "backend": "wasm", device });
    const expected = run(graph, { "feeds": tensors, fetches, "variables": variables?.reference ?? null });
    const actual = executable.run({ "feeds": tensors, "variables": variables?.compiled ?? null });
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `fetch ${index}`));
    const batch = Object.values(tensors)[0]?.shape[0];
    const kernels = executable.plan(batch).nodes.map((node) => `${node.op}:${node.kernel}`);
    [...expected, ...actual, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return kernels;
}

for (const dtype of ["float32", "float64"]) {
    test(`products of every form in ${dtype}, with leftover rows and columns`, () => {
        // Shapes: whole 4 x 8 blocks, and every kind of leftover (rows % 4, columns % 8, an odd column).
        for (const [rows, inner, columns] of [[8, 16, 16], [9, 7, 19], [3, 5, 2], [1, 1, 1], [13, 33, 27]]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [rows, inner], dtype);
            const w = ops.input("w", [inner, columns], dtype);
            const wt = ops.input("wt", [columns, inner], dtype);
            const xt = ops.input("xt", [inner, rows], dtype);
            const sequence = ops.input("sequence", [2, rows, inner], dtype);
            const batchB = ops.input("batchB", [2, inner, columns], dtype);
            const bias = ops.input("bias", [columns], dtype);
            const fetches = [
                ops.matmul(x, w),                                  // matrices
                ops.matmul(sequence, w),                           // a matrix on the last axis
                ops.matmul(sequence, batchB),                      // a batch of products
                ops.matmul(x, ops.transpose(wt)),                  // b transposed, read in place
                ops.matmul(ops.transpose(xt), w),                  // a transposed
                ops.matmul(ops.transpose(xt), ops.transpose(wt)),  // both
                ops.dense(x, w, bias),
                ops.dense(sequence, w, bias, "relu")
            ];
            const kernels = compare(graph, fetches, {
                "x": [numbers(rows * inner), [rows, inner], dtype],
                "w": [numbers(inner * columns), [inner, columns], dtype],
                "wt": [numbers(columns * inner), [columns, inner], dtype],
                "xt": [numbers(inner * rows), [inner, rows], dtype],
                "sequence": [numbers(2 * rows * inner), [2, rows, inner], dtype],
                "batchB": [numbers(2 * inner * columns), [2, inner, columns], dtype],
                "bias": [numbers(columns), [columns], dtype]
            });
            assert.deepEqual(kernels, [
                "matmul:wasm.matmul.simd", "matmul:wasm.matmul.simd", "matmul:wasm.matmul.simd",
                "matmulTransposed:wasm.matmulTransposed.simd", "matmulTransposed:wasm.matmulTransposed.simd", "matmulTransposed:wasm.matmulTransposed.simd",
                "dense:wasm.dense.simd", "dense:wasm.dense.simd"
            ], `${rows} x ${inner} x ${columns}`);
        }
    });
}

test("other dtypes, mixed dtypes and transposes that are not read in place run on the \"js\" kernels", () => {
    const { graph, ops } = newGraph();
    const ints = ops.input("ints", [3, 5], "int32");
    const halves = ops.input("halves", [5, 4], "float16");
    const x = ops.input("x", [3, 5]);
    const q = ops.input("q", [2, 4, 2, 3]);
    const k = ops.input("k", [2, 6, 2, 3]);
    const fetches = [
        ops.matmul(ints, ops.transpose(ints)),
        ops.matmul(x, ops.cast(halves, "float32")),
        ops.matmul(halves, ops.transpose(halves)),
        ops.matmul(ops.transpose(q, [0, 2, 1, 3]), ops.transpose(k, [0, 2, 3, 1]))
    ];
    const kernels = compare(graph, fetches, {
        "ints": [Array.from({ "length": 15 }, () => random.below(2 ** 32) - 2 ** 31), [3, 5], "int32"],
        "halves": [numbers(20).map((value) => (Number.isFinite(value) ? value : 1)), [5, 4], "float16"],
        "x": [numbers(15), [3, 5], "float32"],
        "q": [numbers(48), [2, 4, 2, 3], "float32"],
        "k": [numbers(72), [2, 6, 2, 3], "float32"]
    });
    const products = kernels.filter((kernel) => kernel.startsWith("matmul"));
    assert.deepEqual(products, ["matmulTransposed:js.matmulTransposed.rows", "matmul:wasm.matmul.simd", "matmulTransposed:js.matmulTransposed.rows", "matmulTransposed:js.matmulTransposed.rows"]);
});

test("a training step's products read weights in the device's memory and batches copied into it", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 12]);
    const w = graph.addVariable("w", [12, 10], { "initialValue": numbers(120) });
    const b = graph.addVariable("b", [10], { "initialValue": numbers(10) });
    const hidden = ops.dense(x, ops.read(w), ops.read(b), "relu");
    // The layer, a weight's gradient (x transposed) and an input's gradient (w transposed).
    const fetches = [hidden, ops.matmul(ops.transpose(x), hidden), ops.matmul(hidden, ops.transpose(ops.read(w)))];
    for (const store of ["memory", "host"]) {
        const variables = {
            "reference": new VariableStore(graph),
            "compiled": store === "memory" ? new MemoryVariableStore(graph, device) : new VariableStore(graph)
        };
        const kernels = compare(graph, fetches, { "x": [numbers(7 * 12), [7, 12], "float32"] }, { variables });
        const products = kernels.filter((kernel) => kernel.startsWith("matmul") || kernel.startsWith("dense"));
        assert.deepEqual(products, ["dense:wasm.dense.simd", "matmulTransposed:wasm.matmulTransposed.simd", "matmulTransposed:wasm.matmulTransposed.simd"]);
        variables.compiled.dispose();
    }
});

test("a model trains on \"wasm\" exactly as on \"js\"", async () => {
    const train = async (backend) => {
        const resource = await gw.backend.addResource({ backend });
        const input = new gw.layers.Input({ "shape": [20] });
        const hidden = new gw.layers.Dense({ "units": 24, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const output = new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input], "outputs": [output], "resources": [resource],
            "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam()
        });
        const dataset = new gw.data.Dataset(async (i) => ({
            "x": new gw.data.Tensor(Array.from({ "length": 20 }, (_, j) => Math.sin(i * j)), [20]),
            "y": new gw.data.Tensor([0, 1, 2].map((j) => (i % 3 === j ? 1 : 0)), [3])
        }), { "batch": 13 });
        dataset.add(...Array.from({ "length": 50 }, (_, i) => i));
        const logs = await model.fit(dataset, { "epochs": 3 });
        const kernels = model.plan().nodes.map((node) => node.kernel);
        model.dispose();
        await gw.backend.removeResource(resource);
        return { "losses": logs.map((log) => log.losses.train[0]), kernels };
    };
    const js = await train("js");
    const onWasm = await train("wasm");
    assert.deepEqual(onWasm.losses, js.losses);
    assert.ok(onWasm.kernels.includes("wasm.dense.simd") && onWasm.kernels.includes("wasm.matmulTransposed.simd"), onWasm.kernels.join(", "));
});

test("on several threads, large products stay on the \"js\" kernels, which share them", async () => {
    const threaded = await wasm.createDevice({ "resource": "wasm-products-threads", "options": { "threads": 2 } });
    const { graph, ops } = newGraph();
    const small = ops.matmul(ops.input("a", [8, 8]), ops.input("b", [8, 8]));
    const large = ops.matmul(ops.input("c", [128, 128]), ops.input("d", [128, 128]));
    const executable = new Executable(graph, { "fetches": [small, large] }, { "backend": "wasm", "device": threaded });
    assert.deepEqual(executable.plan().nodes.map((node) => node.kernel), ["wasm.matmul.simd", "js.matmul.rows"]);
    executable.dispose();
    threaded.destroy();
});
