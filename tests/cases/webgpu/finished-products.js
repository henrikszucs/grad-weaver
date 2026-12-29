// GPU cases: products of float32 finished by the element-wise work after them (src/core/compiler/
// epilogues.js, src/backend/webgpu/kernels/finished.js, src/backend/webgpu/shaders/finish.js): a
// matmul, dense or matmulTransposed whose result only one fused group of its shape reads, that
// group's work done as the tiled product stores its results. A dense layer's GELU, a residual added
// after a projection, a scale of the scores' queries, a product of products, a gradient into a
// layer's input with an activation's gradient; a plan of a second batch size (whose "webgpu"
// sources serve any); and those the plan runs apart: a result fetched too, a product of few rows,
// a split sum. Each against the interpreter, and its plan's kernels. They run on the backend of
// the cases ("webgpu", or "vulkan" and "cuda", which finish them too).

import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { agree, caseList, check, compare, gpuBackend, kernelsOf, newGraph } from "./checks.js";
import { finishedAre, graphWithFeeds, linesOf, numbers } from "./finished-convolutions.js";

export const { cases, add } = caseList();

// GELU as BERT's and ConvNeXt's: x / 2 * (1 + erf(x / sqrt(2))).
const gelu = (ops, x) => ops.mul(ops.mul(x, 0.5), ops.add(ops.erf(ops.mul(x, Math.SQRT1_2)), 1));

add("products of float32 finished by the work after them agree with the interpreter: a dense layer's GELU, a residual after a projection, a scale, a product of products, a gradient times an activation's", async ({ device }) => {
    const { graph, ops, feeds, input } = graphWithFeeds();
    // 3 sequences of 10 tokens of 24 features: 30 rows, neither they nor the columns a multiple
    // of a tile.
    const x = input("x", [3, 10, 24], 1);
    const hidden = gelu(ops, ops.dense(x, input("w1", [24, 40], 2), input("b1", [40], 3), "linear"));
    const out = ops.add(ops.dense(hidden, input("w2", [40, 24], 4), input("b2", [24], 5), "linear"), x);
    // Queries scaled by a number, a product of 4 products, and a gradient into a layer's input
    // (the gradient times the weights' transpose) times tanh's gradient at the values before it.
    const queries = ops.mul(ops.matmul(input("q", [30, 24], 6), input("wq", [24, 16], 7)), 0.25);
    const batched = ops.relu(ops.matmul(input("pa", [4, 12, 16], 8), input("pb", [4, 16, 20], 9)));
    const before = input("before", [3, 10, 24], 10);
    const gradient = ops.mul(ops.matmulTransposed(input("g", [3, 10, 40], 11), input("w", [24, 40], 12), null, [1, 0]), ops.sub(1, ops.square(ops.tanh(before))));
    const step = { "fetches": [out, queries, batched, gradient] };
    finishedAre(linesOf(device, graph, step), ["dense", "dense", "matmul", "matmul", "matmulTransposed"], "plan");
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 1e-5 });
});

add("finished products of a plan of a second batch size agree with the interpreter", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 9, 20], "float32");
    const w = ops.input("w", [20, 36], "float32");
    const bias = ops.input("bias", [36], "float32");
    const step = { "fetches": [gelu(ops, ops.dense(x, w, bias, "linear"))] };
    finishedAre(kernelsOf(device, graph, step, 5).nodes.map((node) => `${node.op}: ${node.kernel}`), ["dense"], "plan at batch 5");
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device });
    const reference = new VariableStore(graph);
    const variables = new DeviceVariableStore(graph, device);
    const weights = new Tensor(numbers(20 * 36, 2), [20, 36]);
    const biases = new Tensor(numbers(36, 3), [36]);
    try {
        // The first batch size's plan, then plans of others (on "webgpu", sources that serve any).
        for (const batch of [2, 5, 3]) {
            const rows = new Tensor(numbers(batch * 9 * 20, batch), [batch, 9, 20]);
            const feeds = { "x": rows, "w": weights, "bias": biases };
            const expected = run(graph, { feeds, "fetches": step.fetches, "variables": reference });
            const actual = await executable.run({ feeds, variables });
            actual.forEach((tensor, index) => agree(tensor[VALUES], expected[index][VALUES], "float32", 1e-5, `batch ${batch}, fetch ${index}`));
            [rows, ...actual, ...expected].forEach((tensor) => tensor.dispose());
        }
    } finally {
        executable.dispose();
        variables.dispose();
        weights.dispose();
        biases.dispose();
    }
});

add("products of float32 the plan runs apart from the work after them (a result fetched too, a product of few rows, a split sum) agree with the interpreter", async ({ device }) => {
    const { graph, ops, feeds, input } = graphWithFeeds();
    const fetched = ops.dense(input("x0", [30, 24], 1), input("w0", [24, 40], 2), input("b0", [40], 3), "linear");
    // 2 rows: the kernel of few rows, which takes no finish.
    const few = ops.relu(ops.matmul(input("x1", [2, 64], 4), input("w1", [64, 32], 5)));
    // 16 rows of 32 columns, each a sum of 4,096 (2^21 multiplications, where splitting starts to
    // pay): its sums split into chunks and added in a second pass, which takes no finish.
    const split = ops.relu(ops.matmul(input("x2", [16, 4096], 6), input("w2", [4096, 32], 7)));
    const step = { "fetches": [fetched, gelu(ops, fetched), few, split] };
    const lines = linesOf(device, graph, step);
    finishedAre(lines, [], "plan");
    check(lines.some((line) => line.endsWith("matmul.rows")), `the product of few rows: ${lines.join("; ")}`);
    check(lines.some((line) => line.endsWith("matmul.split")), `the split sum: ${lines.join("; ")}`);
    await compare(device, graph, step, feeds, { "backend": gpuBackend.name, "tolerance": 1e-4 });
});
